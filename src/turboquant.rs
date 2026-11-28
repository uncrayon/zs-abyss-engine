use std::sync::OnceLock;

pub(crate) const HEAD_DIM: usize = 256;
pub(crate) const HEAD_BYTES: usize = 136;

const PAYLOAD: usize = 8;
const KEY_CODE_BYTES: usize = HEAD_DIM * 3 / 8;
const KEY_SIGNS: usize = PAYLOAD + KEY_CODE_BYTES;
const INV_SQRT_DIM: f32 = 1.0 / 16.0;
const QJL_FACTOR: f32 = 1.253_314_1 / HEAD_DIM as f32;

// Lloyd–Max centroids for z = sqrt(D) * x, where x is one coordinate of a
// uniform D-sphere unit vector. Each cell centroid is the conditional mean
// under (1 - z² / D)^((D - 3) / 2), and each cut is a centroid midpoint.
// Solved on the positive half with Gauss–Legendre integration for cell mass
// and the analytic first moment, then reflected about zero.
const KEY_LEVELS: [f32; 8] = [
    -2.141_668_6,
    -1.340_247_3,
    -0.754_667_34,
    -0.244_759_8,
    0.244_759_8,
    0.754_667_34,
    1.340_247_3,
    2.141_668_6,
];
const KEY_CUTS: [f32; 7] = [
    -1.740_958,
    -1.047_457_3,
    -0.499_713_57,
    0.0,
    0.499_713_57,
    1.047_457_3,
    1.740_958,
];
const VALUE_LEVELS: [f32; 16] = [
    -2.710_567,
    -2.057_411_2,
    -1.611_168_1,
    -1.251_989,
    -0.939_713_7,
    -0.655_187_13,
    -0.387_214_03,
    -0.128_133_98,
    0.128_133_98,
    0.387_214_03,
    0.655_187_13,
    0.939_713_7,
    1.251_989,
    1.611_168_1,
    2.057_411_2,
    2.710_567,
];
const VALUE_CUTS: [f32; 15] = [
    -2.383_989,
    -1.834_289_7,
    -1.431_578_5,
    -1.095_851_4,
    -0.797_450_4,
    -0.521_200_6,
    -0.257_674,
    0.0,
    0.257_674,
    0.521_200_6,
    0.797_450_4,
    1.095_851_4,
    1.431_578_5,
    1.834_289_7,
    2.383_989,
];

const D1: usize = KEY_LEVELS.len() + KEY_CUTS.len() + VALUE_LEVELS.len() + VALUE_CUTS.len();
const D2: usize = D1 + HEAD_DIM;
const S: usize = D2 + HEAD_DIM;
const PARAMETER_COUNT: usize = S + HEAD_DIM * HEAD_DIM;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn open_unit(&mut self) -> f64 {
        // 52 bits and the bin midpoint keep both endpoints excluded.
        ((self.next() >> 12) as f64 + 0.5) * (1.0 / (1u64 << 52) as f64)
    }
}

/// Shared CPU/GPU parameters. The codebooks precede D1, D2, and row-major S.
pub(crate) fn parameters() -> &'static [f32] {
    static PARAMETERS: OnceLock<Box<[f32]>> = OnceLock::new();
    PARAMETERS.get_or_init(|| {
        let mut table = Vec::with_capacity(PARAMETER_COUNT);
        table.extend_from_slice(&KEY_LEVELS);
        table.extend_from_slice(&KEY_CUTS);
        table.extend_from_slice(&VALUE_LEVELS);
        table.extend_from_slice(&VALUE_CUTS);
        for seed in [0xc21c_50a4_f4c7_65a3, 0x16b9_6284_5952_bdf0] {
            let mut signs = SplitMix64(seed);
            table.extend((0..HEAD_DIM).map(|_| if signs.next() & 1 == 0 { -1.0 } else { 1.0 }));
        }
        let mut gaussian = SplitMix64(0x5d20_f035_5c87_56bd);
        for _ in 0..HEAD_DIM * HEAD_DIM / 2 {
            let radius = (-2.0 * gaussian.open_unit().ln()).sqrt();
            let (sin, cos) = (std::f64::consts::TAU * gaussian.open_unit()).sin_cos();
            table.extend([(radius * cos) as f32, (radius * sin) as f32]);
        }
        table.into_boxed_slice()
    })
}

fn signed_diagonal(vector: &mut [f32], start: usize) {
    for (value, &sign) in vector.iter_mut().zip(&parameters()[start..start + HEAD_DIM]) {
        *value *= sign;
    }
}

fn hadamard_in_place(vector: &mut [f32]) {
    let mut stride = 1;
    while stride < HEAD_DIM {
        for block in vector.chunks_exact_mut(2 * stride) {
            let (left, right) = block.split_at_mut(stride);
            for (a, b) in left.iter_mut().zip(right) {
                let (x, y) = (*a, *b);
                *a = x + y;
                *b = x - y;
            }
        }
        stride *= 2;
    }
    for value in vector {
        *value *= INV_SQRT_DIM;
    }
}

fn rotate_in_place(vector: &mut [f32; HEAD_DIM]) {
    signed_diagonal(vector, D1);
    hadamard_in_place(vector);
    signed_diagonal(vector, D2);
    hadamard_in_place(vector);
}

pub(crate) fn inverse_rotate_in_place(accum: &mut [f32]) {
    assert_eq!(accum.len(), HEAD_DIM);
    hadamard_in_place(accum);
    signed_diagonal(accum, D2);
    hadamard_in_place(accum);
    signed_diagonal(accum, D1);
}

fn norm(vector: &[f32]) -> f32 {
    vector.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt() as f32
}

fn rotate_unit(input: &[f32]) -> ([f32; HEAD_DIM], f32) {
    assert_eq!(input.len(), HEAD_DIM);
    let norm = norm(input);
    let mut rotated = [0.0; HEAD_DIM];
    if norm != 0.0 {
        for (out, &x) in rotated.iter_mut().zip(input) {
            *out = x / norm;
        }
        rotate_in_place(&mut rotated);
    }
    (rotated, norm)
}

fn sketch(rotated: &[f32; HEAD_DIM]) -> [f32; HEAD_DIM] {
    let mut result = [0.0; HEAD_DIM];
    for (out, row) in result.iter_mut().zip(parameters()[S..].chunks_exact(HEAD_DIM)) {
        *out = row.iter().zip(rotated).map(|(&coefficient, &x)| coefficient * x).sum();
    }
    result
}

fn classify(value: f32, cuts: &[f32]) -> usize {
    cuts.partition_point(|&cut| value > cut)
}

pub(crate) fn encode_key(input: &[f32], dst: &mut [u8]) {
    assert_eq!(dst.len(), HEAD_BYTES);
    let (mut residual, key_norm) = rotate_unit(input);
    dst.fill(0);
    if key_norm == 0.0 {
        return;
    }
    dst[..4].copy_from_slice(&key_norm.to_le_bytes());
    for (packed, group) in dst[PAYLOAD..KEY_SIGNS].chunks_exact_mut(3)
        .zip(residual.chunks_exact_mut(8))
    {
        let mut word = 0u32;
        for (index, value) in group.iter_mut().enumerate() {
            let code = classify(*value * 16.0, &KEY_CUTS);
            word |= (code as u32) << (index * 3);
            *value -= KEY_LEVELS[code] * INV_SQRT_DIM;
        }
        packed.copy_from_slice(&word.to_le_bytes()[..3]);
    }
    let residual_norm = norm(&residual) * key_norm;
    dst[4..PAYLOAD].copy_from_slice(&residual_norm.to_le_bytes());
    // Positive scaling into actual key units leaves all sketch signs intact.
    for (i, &value) in sketch(&residual).iter().enumerate() {
        if value >= 0.0 {
            dst[KEY_SIGNS + i / 8] |= 1 << (i % 8);
        }
    }
}

pub(crate) fn encode_value(input: &[f32], dst: &mut [u8]) {
    assert_eq!(dst.len(), HEAD_BYTES);
    let (rotated, value_norm) = rotate_unit(input);
    dst.fill(0);
    if value_norm == 0.0 {
        return;
    }
    dst[..4].copy_from_slice(&value_norm.to_le_bytes());
    for (packed, pair) in dst[PAYLOAD..].iter_mut().zip(rotated.chunks_exact(2)) {
        let lo = classify(pair[0] * 16.0, &VALUE_CUTS) as u8;
        let hi = classify(pair[1] * 16.0, &VALUE_CUTS) as u8;
        *packed = lo | (hi << 4);
    }
}

pub(crate) struct Query {
    rotated: [f32; HEAD_DIM],
    projected: [f32; HEAD_DIM],
}

pub(crate) fn prepare_query(input: &[f32]) -> Query {
    let mut rotated = [0.0; HEAD_DIM];
    rotated.copy_from_slice(input);
    rotate_in_place(&mut rotated);
    Query { rotated, projected: sketch(&rotated) }
}

pub(crate) fn key_dot(query: &Query, packet: &[u8]) -> f32 {
    assert_eq!(packet.len(), HEAD_BYTES);
    let key_norm = f32::from_le_bytes(packet[..4].try_into().unwrap());
    if key_norm == 0.0 {
        return 0.0;
    }
    let residual_norm = f32::from_le_bytes(packet[4..PAYLOAD].try_into().unwrap());
    let mut approximate = 0.0;
    for (packed, group) in packet[PAYLOAD..KEY_SIGNS].chunks_exact(3)
        .zip(query.rotated.chunks_exact(8))
    {
        let mut word = u32::from_le_bytes([packed[0], packed[1], packed[2], 0]);
        for &q in group {
            approximate += q * KEY_LEVELS[(word & 7) as usize];
            word >>= 3;
        }
    }
    let mut correction = 0.0;
    for (i, &projected) in query.projected.iter().enumerate() {
        let positive = packet[KEY_SIGNS + i / 8] & (1 << (i % 8)) != 0;
        correction += if positive { projected } else { -projected };
    }
    (key_norm * INV_SQRT_DIM) * approximate + (residual_norm * QJL_FACTOR) * correction
}

pub(crate) fn value_mad(packet: &[u8], weight: f32, accum_rotated: &mut [f32]) {
    assert_eq!(packet.len(), HEAD_BYTES);
    assert_eq!(accum_rotated.len(), HEAD_DIM);
    let value_norm = f32::from_le_bytes(packet[..4].try_into().unwrap());
    if value_norm == 0.0 || weight == 0.0 {
        return;
    }
    let scale = (value_norm * INV_SQRT_DIM) * weight;
    for (&packed, pair) in packet[PAYLOAD..].iter().zip(accum_rotated.chunks_exact_mut(2)) {
        pair[0] = VALUE_LEVELS[(packed & 15) as usize].mul_add(scale, pair[0]);
        pair[1] = VALUE_LEVELS[(packed >> 4) as usize].mul_add(scale, pair[1]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head(seed: u64) -> [f32; HEAD_DIM] {
        let mut rng = SplitMix64(seed);
        std::array::from_fn(|_| (2.0 * rng.open_unit() - 1.0) as f32)
    }

    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(&a, &b)| a * b).sum()
    }

    #[test]
    fn rotation_preserves_dot_and_is_invertible() {
        let x = head(17);
        let y = head(19);
        let mut xr = x;
        let mut yr = y;
        rotate_in_place(&mut xr);
        rotate_in_place(&mut yr);
        assert!((dot(&x, &y) - dot(&xr, &yr)).abs() < 2e-5);
        assert!((norm(&x) - norm(&xr)).abs() < 2e-6);
        inverse_rotate_in_place(&mut xr);
        for (&actual, &expected) in xr.iter().zip(&x) {
            assert!((actual - expected).abs() < 5e-7);
        }
    }

    #[test]
    fn shared_parameters_match_the_spherical_codebooks() {
        let p = parameters();
        assert_eq!(p.len(), 66094);
        assert!(std::ptr::eq(p, parameters()));
        assert_eq!(&p[..8], &KEY_LEVELS);
        assert_eq!(&p[8..15], &KEY_CUTS);
        assert_eq!(&p[15..31], &VALUE_LEVELS);
        assert_eq!(&p[31..46], &VALUE_CUTS);
        assert!(p[46..558].iter().all(|&value| value == -1.0 || value == 1.0));
        assert_ne!(&p[46..302], &p[302..558]);
        assert!(p[558..].iter().all(|value| value.is_finite()));

        fn density(z: f64) -> f64 {
            (1.0 - z * z / 256.0).max(0.0).powf(126.5)
        }

        for (levels, cuts) in [(&KEY_LEVELS[..], &KEY_CUTS[..]), (&VALUE_LEVELS[..], &VALUE_CUTS[..])] {
            let bounds: Vec<f64> = std::iter::once(-16.0)
                .chain(cuts.iter().copied().map(f64::from))
                .chain(std::iter::once(16.0))
                .collect();
            for (i, &level) in levels.iter().enumerate() {
                let (a, b) = (bounds[i], bounds[i + 1]);
                let mut mass = 0.0;
                let mut moment = 0.0;
                // Independent quadrature checks the conditional-mean condition.
                for cell in 0..4096 {
                    let z = a + (b - a) * (f64::from(cell) + 0.5) / 4096.0;
                    let d = density(z);
                    mass += d;
                    moment += d * z;
                }
                assert!((f64::from(level) - moment / mass).abs() < 1e-5);
                if i < cuts.len() {
                    assert!((cuts[i] - (level + levels[i + 1]) * 0.5).abs() < 3e-7);
                    assert_eq!(classify(cuts[i], cuts), i);
                }
            }
        }
    }

    #[test]
    fn packs_codes_signs_and_reserved_bytes() {
        let original = head(31);
        let mut key = [0xa7; HEAD_BYTES];
        let mut value = [0xa7; HEAD_BYTES];
        encode_key(&original, &mut key);
        encode_value(&original, &mut value);
        let (rotated, original_norm) = rotate_unit(&original);
        assert_eq!(&key[..4], &original_norm.to_le_bytes());
        assert_eq!(&value[..4], &original_norm.to_le_bytes());
        assert_eq!(&value[4..8], &[0; 4]);

        let mut residual = rotated;
        for (i, &coordinate) in rotated.iter().enumerate() {
            let bits = i * 3;
            let mut key_index = 0;
            for j in 0..3 {
                let bit = bits + j;
                key_index |= usize::from((key[8 + bit / 8] >> (bit % 8)) & 1) << j;
            }
            let value_index = (value[8 + i / 2] >> (4 * (i % 2))) & 15;
            assert_eq!(key_index, KEY_CUTS.iter().filter(|&&cut| cut < coordinate * 16.0).count());
            assert_eq!(usize::from(value_index), VALUE_CUTS.iter().filter(|&&cut| cut < coordinate * 16.0).count());
            residual[i] -= KEY_LEVELS[key_index] * INV_SQRT_DIM;
        }
        assert_eq!(&key[4..8], &(norm(&residual) * original_norm).to_le_bytes());
        for (i, row) in parameters()[558..].chunks_exact(256).enumerate() {
            assert_eq!((key[104 + i / 8] >> (i % 8)) & 1, u8::from(dot(row, &residual) >= 0.0));
        }
    }

    #[test]
    fn zero_packets_and_zero_weights_are_neutral() {
        let zero = [0.0; HEAD_DIM];
        let mut key = [0xa7; HEAD_BYTES];
        let mut value = [0xa7; HEAD_BYTES];
        encode_key(&zero, &mut key);
        encode_value(&zero, &mut value);
        assert_eq!(key, [0; HEAD_BYTES]);
        assert_eq!(value, [0; HEAD_BYTES]);
        let input = head(23);
        let query = prepare_query(&input);
        assert_eq!(key_dot(&query, &key), 0.0);
        let mut accum = input;
        value_mad(&value, 2.0, &mut accum);
        assert_eq!(accum, input);
        encode_value(&input, &mut value);
        value_mad(&value, 0.0, &mut accum);
        assert_eq!(accum, input);
    }

    #[test]
    fn score_combines_codebook_dot_and_residual_sketch() {
        let mut query = Query {
            rotated: [0.0; HEAD_DIM],
            projected: [0.0; HEAD_DIM],
        };
        query.rotated[0] = 2.0;
        query.projected[0] = 3.0;
        query.projected[9] = -2.0;
        let mut packet = [0; HEAD_BYTES];
        packet[0..4].copy_from_slice(&32.0f32.to_le_bytes());
        packet[4..8].copy_from_slice(&4.25f32.to_le_bytes());
        packet[8] = 7;
        packet[104] = 1;
        let expected = 4.0 * KEY_LEVELS[7]
            + 4.25 * (std::f32::consts::PI / 2.0).sqrt() * 5.0 / 256.0;
        assert!((key_dot(&query, &packet) - expected).abs() < 1e-6);
    }

    #[test]
    fn approximates_dense_scores_and_weighted_values() {
        let mut squared_error = 0.0;
        let mut packet = [0; HEAD_BYTES];
        for i in 0..24 {
            let key = head(100 + i);
            let input = head(400 + i);
            let query = prepare_query(&input);
            encode_key(&key, &mut packet);
            let error = (key_dot(&query, &packet) - dot(&key, &input)) / (norm(&key) * norm(&input));
            squared_error += error * error;
        }
        assert!((squared_error / 24.0).sqrt() < 0.025);

        let mut accum = [0.0; HEAD_DIM];
        let mut dense = [0.0; HEAD_DIM];
        for (value, weight) in [(head(713), 0.7), (head(941), 0.3)] {
            encode_value(&value, &mut packet);
            value_mad(&packet, weight, &mut accum);
            for (result, x) in dense.iter_mut().zip(value) {
                *result += x * weight;
            }
        }
        inverse_rotate_in_place(&mut accum);
        for (actual, &expected) in accum.iter_mut().zip(&dense) {
            *actual -= expected;
        }
        assert!(norm(&accum) / norm(&dense) < 0.13);
    }
}
