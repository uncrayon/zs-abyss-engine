use abyss::model::{tree_flash_decoding_gqa, FullAttentionKvCache, Qwen38Config, Qwen38RuntimeState};
use abyss::quant::KvCacheType;

const D: usize = 256;
const KV_HEADS: usize = 4;
const Q_HEADS: usize = 24;
const Q_WIDTH: usize = D * Q_HEADS;
const PREFIX: usize = 3;
const PARENTS: [Option<usize>; 6] = [None, Some(0), Some(0), Some(1), Some(2), Some(4)];

fn config(format: KvCacheType) -> Qwen38Config {
    Qwen38Config { n_layer: 1, full_attn_interval: 1, kv_type: format, ..Default::default() }
}

fn vector(seed: usize, width: usize) -> Vec<f32> {
    let mut x = (seed as u32 + 1).wrapping_mul(0x9e3779b9);
    (0..width).map(|_| {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        (x >> 16) as f32 / 16384.0 - 2.0
    }).collect()
}

fn state_with_rows(format: KvCacheType, rows: &[usize]) -> Qwen38RuntimeState {
    let mut state = Qwen38RuntimeState::new(&config(format), 8);
    let kv = state.full_attn_kv[0].as_mut().unwrap();
    for row in rows {
        kv.push_token_kv(&vector(2 * row, D * KV_HEADS), &vector(2 * row + 1, D * KV_HEADS));
    }
    state.n_past = rows.len();
    state.rope_pos = rows.len() as i32;
    state
}

fn attend(cache: &FullAttentionKvCache, nodes: &[usize], past: usize, parents: Option<&[Option<usize>]>) -> Vec<f32> {
    let q: Vec<_> = nodes.iter().flat_map(|n| vector(150 + n, Q_WIDTH)).collect();
    let gate: Vec<_> = nodes.iter().flat_map(|n| vector(250 + n, Q_WIDTH)).collect();
    tree_flash_decoding_gqa(&q, &gate, cache, nodes.len(), Q_HEADS, KV_HEADS, D, past, parents)
}

fn assert_same_output(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    assert!(actual.iter().all(|x| x.is_finite()));
    assert!(actual.iter().any(|x| x.abs() > 0.01));
    for (i, (x, y)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "attention output component {i}");
    }
}

#[test]
fn masked_tree_matches_only_its_ancestors_and_commit_preserves_packed_rows() {
    let mode = KvCacheType::from_str("turbo4").unwrap();
    assert_eq!(mode.row_bytes(D), 136);
    assert_eq!(mode.row_bytes(KV_HEADS * D), 544);
    let mut tree = state_with_rows(mode, &(0..PREFIX + PARENTS.len()).collect::<Vec<_>>());
    let cache = tree.full_attn_kv[0].as_ref().unwrap();
    let prefill_nodes: Vec<_> = (0..PREFIX).collect();
    let prefill = attend(cache, &prefill_nodes, 0, None);
    for pos in 0..PREFIX {
        let rows: Vec<_> = (0..=pos).collect();
        let partial = state_with_rows(mode, &rows);
        let expected = attend(partial.full_attn_kv[0].as_ref().unwrap(), &[pos], pos, None);
        assert_same_output(&prefill[pos * Q_WIDTH..(pos + 1) * Q_WIDTH], &expected);
    }

    let nodes: Vec<_> = (0..PARENTS.len()).collect();
    let outputs = attend(cache, &nodes, PREFIX, Some(&PARENTS));
    // A dense decode on the compact ancestor chain is an independent visibility oracle.
    for node in nodes {
        let mut ancestors = Vec::new();
        let mut cur = Some(node);
        while let Some(i) = cur {
            ancestors.push(PREFIX + i);
            cur = PARENTS[i];
        }
        let mut rows: Vec<_> = (0..PREFIX).collect();
        rows.extend(ancestors.into_iter().rev());
        let chain = state_with_rows(mode, &rows);
        let expected = attend(chain.full_attn_kv[0].as_ref().unwrap(), &[node], rows.len() - 1, None);
        assert_same_output(&outputs[node * Q_WIDTH..(node + 1) * Q_WIDTH], &expected);
    }

    let accepted = [0, 2, 4, 5];
    tree.n_past = PREFIX;
    tree.rope_pos = PREFIX as i32;
    tree.commit_verified_tree_path(&config(mode), PREFIX, &accepted, 6);
    let rows: Vec<_> = (0..PREFIX).chain(accepted.iter().map(|i| PREFIX + i)).collect();
    let fresh = state_with_rows(mode, &rows);
    assert_eq!(tree.memory_bytes(), rows.len() * KV_HEADS * 2 * 136);
    let bytes = tree.to_bytes();
    assert_eq!(bytes, fresh.to_bytes(), "packed keys, values and committed state");

    let mut cursor = 0;
    let restored = Qwen38RuntimeState::from_bytes(&bytes, &mut cursor).unwrap();
    assert_eq!(cursor, bytes.len());
    assert_eq!(restored.to_bytes(), bytes);
    let continuation = attend(restored.full_attn_kv[0].as_ref().unwrap(), &[5], rows.len() - 1, None);
    assert_same_output(&continuation, &outputs[5 * Q_WIDTH..6 * Q_WIDTH]);
}

#[test]
fn rejects_truncated_or_mislabeled_turbo_state() {
    let bytes = state_with_rows(KvCacheType::TurboQuant4, &[0]).to_bytes();
    for end in [0, 15, 28, bytes.len() / 2, bytes.len() - 1] {
        assert!(Qwen38RuntimeState::from_bytes(&bytes[..end], &mut 0).is_err());
    }
    // 28-byte state header, one layer tag, then the KV format.
    assert_eq!(&bytes[28..30], &[2, 2]);
    let mut unknown = bytes.clone();
    unknown[29] = 255;
    assert!(Qwen38RuntimeState::from_bytes(&unknown, &mut 0).is_err());
    let mut wrong_width = bytes;
    wrong_width[30..38].copy_from_slice(&256u64.to_le_bytes());
    assert!(Qwen38RuntimeState::from_bytes(&wrong_width, &mut 0).is_err());
}

#[test]
fn reads_legacy_single_layer_state_and_rewrites_identical_bytes() {
    for (format, code) in [(KvCacheType::Q8_0, 0), (KvCacheType::F16, 1)] {
        // Construct the legacy wire format independently of the serializer.
        let mut old = Vec::new();
        old.extend(1u64.to_le_bytes()); // n_past
        old.extend(1i32.to_le_bytes()); // rope position
        old.extend(8u64.to_le_bytes()); // max tree slots
        old.extend(1u64.to_le_bytes()); // layers
        old.extend([2, code]);
        old.extend((D as u64).to_le_bytes());
        old.extend(1u64.to_le_bytes()); // committed rows
        for field in 0..6 {
            let (elements, width) = match (code, field) {
                (0, 0 | 1) => (272, 1),
                (1, 2 | 3) => (D, 2),
                _ => (0, 1),
            };
            old.extend((elements as u64).to_le_bytes());
            old.resize(old.len() + elements * width, 0);
        }
        let mut cursor = 0;
        let state = Qwen38RuntimeState::from_bytes(&old, &mut cursor).unwrap();
        assert_eq!(cursor, old.len());
        assert_eq!(state.full_attn_kv[0].as_ref().unwrap().kv_type, format);
        assert_eq!(state.to_bytes(), old);
    }
}

#[cfg(not(abyss_rocm))]
#[test]
fn slot_archive_rejects_wrong_format_and_truncation_without_replacing_live_prefix() {
    use abyss::engine::{AbyssEngine, EngineConfig, PrefixCheckpoint};
    use abyss::gguf::{GgufBuilder, GgufFile};
    use abyss::quant::GgmlType;
    use std::{fs, time::{SystemTime, UNIX_EPOCH}};

    let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("abyss-turbo-slot-{}-{stamp}", std::process::id()));
    let open = |mode, dim| {
        let mut model = GgufBuilder::new();
        model.add_u32("qwen35.block_count", 1);
        model.add_u32("qwen35.full_attention_interval", 1);
        model.add_u32("qwen35.attention.key_length", dim);
        model.add_tensor("token_embd.weight", &[1, 64], GgmlType::F32, vec![0; 256]);
        let cfg = EngineConfig { kv_type: mode, slot_save_path: dir.clone(), ..Default::default() };
        AbyssEngine::from_gguf_files(GgufFile::from_bytes(model.build()).unwrap(), None, None, cfg)
    };
    let mode = KvCacheType::TurboQuant4;
    assert!(open(mode, 128).is_err());
    let mut writer = open(mode, 256).unwrap();
    let original = state_with_rows(mode, &[0, 1, 2]);
    let expected_bytes = original.to_bytes();
    writer.active_slot = Some(PrefixCheckpoint {
        tokens: vec![7, 8, 9], target_state: original, draft_state: None,
    });
    let (archive, _, n) = writer.save_slot("test.bin").unwrap();
    assert_eq!(n, 3);
    let bytes = fs::read(&archive).unwrap();
    assert_eq!(&bytes[..8], b"ABYSTQ01");
    drop(writer);

    let mut reader = open(mode, 256).unwrap();
    assert_eq!(reader.restore_slot("test.bin").unwrap(), 3);
    assert_eq!(reader.active_slot.as_ref().unwrap().target_state.to_bytes(), expected_bytes);
    let mut legacy = open(KvCacheType::Q8_0, 256).unwrap();
    assert!(legacy.restore_slot("test.bin").is_err());
    assert!(legacy.active_slot.is_none());

    for damaged in [bytes[..bytes.len() - 1].to_vec(), {
        let mut legacy_magic = bytes.clone();
        legacy_magic[..8].copy_from_slice(b"ABYSSLOT");
        legacy_magic
    }] {
        fs::write(&archive, damaged).unwrap();
        assert!(reader.restore_slot("test.bin").is_err());
        let slot = reader.active_slot.as_ref().unwrap();
        assert_eq!(slot.tokens, [7, 8, 9]);
        assert_eq!(slot.target_state.to_bytes(), expected_bytes);
        assert_eq!(reader.checkpoint_store.checkpoints.len(), 1);
    }
    fs::remove_dir_all(&dir).unwrap();
}
