use std::convert::TryInto;

#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ4_XS = 23,
    BF16 = 30,
    /// Mainline `llama.cpp` `GGML_TYPE_NVFP4` (ID 40, 36 B / 64 elems, 4×16 split-half sub-blocks).
    GgmlNvFp4 = 40,
    Q4_0RocmFp4 = 100,
    Q4_0RocmFp4Fast = 101,
    AbyssQ4G32 = 102,
    AbyssQ5G32 = 103,
    AbyssQ4_128Z6 = 104,
    AbyssQ5_128Z6 = 105,
    NvFp4 = 106,
    MxFp8 = 107,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvCacheType {
    Q8_0,
    F16,
    TurboQuant4,
}

impl Default for KvCacheType {
    fn default() -> Self {
        Self::Q8_0
    }
}

impl KvCacheType {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "q8_0" | "q8" => Ok(Self::Q8_0),
            "f16" | "fp16" => Ok(Self::F16),
            "turbo4" => Ok(Self::TurboQuant4),
            other => Err(format!("Unsupported KV cache type '{}', expected q8_0, f16, or turbo4", other)),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Q8_0 => "q8_0",
            Self::F16 => "f16",
            Self::TurboQuant4 => "turbo4",
        }
    }

    #[inline]
    pub const fn row_bytes(self, kv_dim: usize) -> usize {
        match self {
            Self::Q8_0 => (kv_dim / 32) * 34,
            Self::F16 => kv_dim * 2,
            Self::TurboQuant4 => kv_dim / crate::turboquant::HEAD_DIM * crate::turboquant::HEAD_BYTES,
        }
    }

    pub(crate) fn validate_head_dim(self, head_dim: usize) -> Result<(), String> {
        if self == Self::TurboQuant4 && head_dim != crate::turboquant::HEAD_DIM {
            return Err(format!("turbo4 requires attention head dimension {}, got {head_dim}", crate::turboquant::HEAD_DIM));
        }
        Ok(())
    }
}

#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ8_0 {
    pub d: u16,
    pub qs: [i8; 32],
}

#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ8_1 {
    pub d: u16,
    pub s: u16,
    pub qs: [i32; 8],
}

/// 128-element, 8-byte-aligned verbatim `NVFP4` super-block (`GgmlType::NvFp4 = 106`,
/// `72 B / 128 = 4.50 bpw`). Matches `inkling_block_nvfp4_t` in `kernels/inkling_quant.h`.
///
/// - `e4m3_scales`: 8× OCP FP8 `E4M3FN` block scales for 8 groups of 16 elements.
/// - `qs`: 64 bytes = 128 adjacent-pair `E2M1` nibbles (`lo = 2*j`, `hi = 2*j + 1`).
/// - Per-expert outer scale `amax[e] / denom` is stored in companion F32 `*.nvfp4_scale`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockNvFp4 {
    pub e4m3_scales: [u32; 2],
    pub qs: [u32; 16],
}

/// 128-element, 4-byte-aligned verbatim `MXFP8` super-block (`GgmlType::MxFp8 = 107`,
/// `132 B / 128 = 8.25 bpw`). Matches `inkling_block_mxfp8_t` in `kernels/inkling_quant.h`.
///
/// - `ue8m0_4`: 4× `UE8M0` exponent scales (`ldexp(1.0, e - 127)`) for 4 groups of 32 elements.
/// - `fp8`: 128× OCP FP8 `E4M3FN` weight bytes in contiguous element order.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockMxFp8 {
    pub ue8m0_4: u32,
    pub fp8: [u32; 32],
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self, String> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            9 => Ok(Self::Q8_1),
            12 => Ok(Self::Q4_K),
            13 => Ok(Self::Q5_K),
            14 => Ok(Self::Q6_K),
            20 => Ok(Self::IQ4_NL),
            21 => Ok(Self::IQ3_S),
            23 => Ok(Self::IQ4_XS),
            30 => Ok(Self::BF16),
            40 => Ok(Self::GgmlNvFp4),
            100 => Ok(Self::Q4_0RocmFp4),
            101 => Ok(Self::Q4_0RocmFp4Fast),
            102 => Ok(Self::AbyssQ4G32),
            103 => Ok(Self::AbyssQ5G32),
            104 => Ok(Self::AbyssQ4_128Z6),
            105 => Ok(Self::AbyssQ5_128Z6),
            106 => Ok(Self::NvFp4),
            107 => Ok(Self::MxFp8),
            other => Err(format!("Unsupported GGUF tensor type id: {}", other)),
        }
    }

    #[inline]
    pub const fn is_abyss_native(self) -> bool {
        matches!(
            self,
            Self::AbyssQ4G32 | Self::AbyssQ5G32 | Self::AbyssQ4_128Z6 | Self::AbyssQ5_128Z6
        )
    }

    #[inline]
    pub const fn is_inkling_native(self) -> bool {
        matches!(self, Self::NvFp4 | Self::MxFp8)
    }

    #[inline]
    pub const fn block_elements(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::Q8_1
            | Self::IQ4_NL
            | Self::Q4_0RocmFp4
            | Self::Q4_0RocmFp4Fast
            | Self::AbyssQ4G32
            | Self::AbyssQ5G32 => 32,
            Self::GgmlNvFp4 => 64,
            Self::AbyssQ4_128Z6 | Self::AbyssQ5_128Z6 | Self::NvFp4 | Self::MxFp8 => 128,
            Self::Q4_K | Self::Q5_K | Self::Q6_K | Self::IQ3_S | Self::IQ4_XS => 256,
        }
    }

    /// Alias matching ggml's `ggml_blck_size`.
    #[inline]
    pub const fn block_size(self) -> usize {
        self.block_elements()
    }

    #[inline]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::GgmlNvFp4 => 36,
            Self::Q4_0 => 18,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
            Self::IQ4_NL => 18,
            Self::IQ3_S => 110,
            Self::IQ4_XS => 136,
            Self::Q4_0RocmFp4 => 18,
            Self::Q4_0RocmFp4Fast => 17,
            Self::AbyssQ4G32 => 20,
            Self::AbyssQ5G32 => 24,
            Self::AbyssQ4_128Z6 => 72,
            Self::AbyssQ5_128Z6 => 88,
            Self::NvFp4 => 72,
            Self::MxFp8 => 132,
        }
    }

    /// Alias matching ggml's `ggml_type_size`.
    #[inline]
    pub const fn type_size(self) -> usize {
        self.block_bytes()
    }

    #[inline]
    pub const fn row_bytes(self, n_cols: usize) -> usize {
        (n_cols / self.block_elements()) * self.block_bytes()
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q4_K => "Q4_K",
            Self::Q5_K => "Q5_K",
            Self::Q6_K => "Q6_K",
            Self::IQ4_NL => "IQ4_NL",
            Self::IQ3_S => "IQ3_S",
            Self::IQ4_XS => "IQ4_XS",
            Self::BF16 => "BF16",
            Self::GgmlNvFp4 => "GGML_NVFP4",
            Self::Q4_0RocmFp4 => "Q4_0RocmFp4",
            Self::Q4_0RocmFp4Fast => "Q4_0RocmFp4Fast",
            Self::AbyssQ4G32 => "ABYSS_Q4_G32",
            Self::AbyssQ5G32 => "ABYSS_Q5_G32",
            Self::AbyssQ4_128Z6 => "ABYSS_Q4_128Z6",
            Self::AbyssQ5_128Z6 => "ABYSS_Q5_128Z6",
            Self::NvFp4 => "NVFP4",
            Self::MxFp8 => "MXFP8",
        }
    }
}

pub const QK_K: usize = 256;

/// Verbatim `kvalues_iq4nl` table from `llama.cpp`'s `ggml-common.h`.
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Verbatim `iq3s_grid` table from `llama.cpp`'s `ggml-common.h`.
pub const IQ3S_GRID: [u32; 512] = [
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
];

/// Verbatim `get_scale_min_k4` from `llama.cpp`'s `ggml-quants.c`.
#[inline]
pub fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

pub const KVALUES_ROCMFP4: [f32; 16] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0,
    0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -10.0,
];

/// Standard OCP FP4 `E2M1` signed 4-bit nibble lookup table used by `NVFP4 (106)`.
/// Bit 3 is sign (`0` = positive, `1` = negative); bits 2..0 encode `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`.
pub const KVALUES_NVFP4_E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Verbatim `kvalues_mxfp4` (`= 2 * E2M1`) table from `llama.cpp` `ggml-common.h` used by `GGML_TYPE_NVFP4 (40)`.
pub const KVALUES_MXFP4: [i8; 16] = [
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
];

/// Verbatim `ggml_ue4m3_to_fp32` from `llama.cpp` `ggml-impl.h:521` (returns `0.5 * UE4M3` to pair with `KVALUES_MXFP4`).
#[inline]
pub fn ggml_ue4m3_to_f32(x: u8) -> f32 {
    if x == 0 || x == 0x7F {
        return 0.0;
    }
    let exp = ((x >> 3) & 0x0F) as i32;
    let man = (x & 0x07) as f32;
    let raw = if exp == 0 {
        man * 2.0f32.powi(-9)
    } else {
        (1.0 + man * 0.125) * 2.0f32.powi(exp - 7)
    };
    raw * 0.5
}

/// Exact OCP FP8 `E4M3FN` (1 sign, 4 exponent bias 7, 3 mantissa, `0x7F`/`0xFF` = NaN, max 448.0)
/// conversion to IEEE-754 `f32`. Matches `torch.float8_e4m3fn` and `llama.cpp` `inkling2.py` bit-for-bit.
#[inline]
pub fn fp8_e4m3fn_to_f32(b: u8) -> f32 {
    if (b & 0x7F) == 0x7F {
        return f32::NAN;
    }
    let exp = ((b & 0x7F) >> 3) as i32;
    let mant = (b & 0x07) as f32;
    let val = if exp == 0 {
        mant * 2.0f32.powi(-9)
    } else {
        (1.0 + mant * 0.125) * 2.0f32.powi(exp - 7)
    };
    if (b & 0x80) != 0 {
        -val
    } else {
        val
    }
}

/// Exact `UE8M0` power-of-two scale byte (`ldexp(1.0f, b - 127)`, `255` = NaN) used by `MXFP8 (107)`.
/// Matches `np.ldexp(1.0, b - 127)` bit-for-bit including subnormal `b = 0 -> 2^-127`.
#[inline]
pub fn ue8m0_to_f32(b: u8) -> f32 {
    match b {
        0 => f32::from_bits(0x0040_0000), // 2^-127 (subnormal f32)
        255 => f32::NAN,
        e => f32::from_bits((e as u32) << 23), // 2^(e - 127)
    }
}

/// Packs one contiguous row of `K` elements (`K % 128 == 0`) from official safetensors
/// `NVFP4` nibble bytes (`K / 2`) + `E4M3FN` group-16 scale bytes (`K / 16`) verbatim into
/// `GgmlType::NvFp4 (106)` super-blocks (`(K / 128) * 72` bytes) with zero re-quantization.
pub fn pack_nvfp4_row_verbatim(packed_nibbles: &[u8], scales_e4m3: &[u8], dst: &mut [u8]) {
    assert_eq!(packed_nibbles.len() % 64, 0, "NVFP4 row nibbles must be multiple of 64 B (K % 128 == 0)");
    let n_blocks = packed_nibbles.len() / 64;
    assert_eq!(scales_e4m3.len(), n_blocks * 8, "NVFP4 scale length mismatch");
    assert_eq!(dst.len(), n_blocks * 72, "NVFP4 dst length mismatch");
    for b in 0..n_blocks {
        let blk = &mut dst[b * 72..(b + 1) * 72];
        blk[0..8].copy_from_slice(&scales_e4m3[b * 8..(b + 1) * 8]);
        blk[8..72].copy_from_slice(&packed_nibbles[b * 64..(b + 1) * 64]);
    }
}

/// Packs one contiguous row of `K` elements (`K % 128 == 0`) from official safetensors
/// `MXFP8` `E4M3FN` weight bytes (`K`) + `UE8M0` group-32 scale bytes (`K / 32`) verbatim into
/// `GgmlType::MxFp8 (107)` super-blocks (`(K / 128) * 132` bytes) with zero re-quantization.
pub fn pack_mxfp8_row_verbatim(fp8_weights: &[u8], scales_ue8m0: &[u8], dst: &mut [u8]) {
    assert_eq!(fp8_weights.len() % 128, 0, "MXFP8 row weights must be multiple of 128 B (K % 128 == 0)");
    let n_blocks = fp8_weights.len() / 128;
    assert_eq!(scales_ue8m0.len(), n_blocks * 4, "MXFP8 scale length mismatch");
    assert_eq!(dst.len(), n_blocks * 132, "MXFP8 dst length mismatch");
    for b in 0..n_blocks {
        let blk = &mut dst[b * 132..(b + 1) * 132];
        blk[0..4].copy_from_slice(&scales_ue8m0[b * 4..(b + 1) * 4]);
        blk[4..132].copy_from_slice(&fp8_weights[b * 128..(b + 1) * 128]);
    }
}

#[inline]
pub fn fp16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

#[inline]
pub fn f32_to_fp16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x007F_FFFF;

    if exp <= 0 {
        if exp < -10 {
            sign
        } else {
            let m = (mant | 0x0080_0000) >> (1 - exp + 13);
            sign | (m as u16)
        }
    } else if exp >= 0x1F {
        sign | 0x7C00
    } else {
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }
}

/// IEEE-754 round-to-nearest-even FP32 -> FP16 conversion (matches HIP `static_cast<_Float16>(f)`).
#[inline]
pub fn f32_to_fp16_rne(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp_raw = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp_raw == 0xFF {
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((mant >> 13) as u16)
        };
    }

    let exp = exp_raw - 127 + 15;
    if exp >= 0x1F {
        return sign | 0x7C00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let full_mant = mant | 0x0080_0000;
        let shift = (1 - exp + 13) as u32;
        let half = 1u32 << (shift - 1);
        let rem = full_mant & ((1u32 << shift) - 1);
        let mut q = full_mant >> shift;
        if rem > half || (rem == half && (q & 1) != 0) {
            q += 1;
        }
        return sign | (q as u16);
    }

    let rem = mant & 0x1FFF;
    let mut m = mant >> 13;
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) != 0) {
        m += 1;
    }
    if m == 0x0400 {
        sign | (((exp + 1) as u16) << 10)
    } else {
        sign | ((exp as u16) << 10) | (m as u16)
    }
}

/// IEEE-754 round-to-nearest-even FP32 -> BF16 conversion.
#[inline]
pub fn f32_to_bf16_rne(val: f32) -> u16 {
    let bits = val.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040; // preserve quiet NaN
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn ue4m3_to_f32(b: u8) -> f32 {
    if b == 0 || b >= 0x7F {
        return 0.0;
    }
    let exp = (b >> 3) as i32;
    let mant = (b & 0x07) as f32;
    if exp == 0 {
        mant * 2.0f32.powi(-10)
    } else {
        (8.0 + mant) * 2.0f32.powi(exp - 11)
    }
}

#[inline]
pub fn f32_to_ue4m3(scale: f32) -> u8 {
    if scale <= 0.0 {
        return 0;
    }
    let mut best_byte = 1u8;
    let mut best_err = f32::MAX;
    for b in 1..=0x7Eu8 {
        let v = ue4m3_to_f32(b);
        let err = (v - scale).abs();
        if err < best_err {
            best_err = err;
            best_byte = b;
        }
    }
    best_byte
}

pub fn dequantize_row_to_f32(raw_row: &[u8], dtype: GgmlType, n_cols: usize, weight_scale: f32, dst: &mut [f32]) {
    debug_assert_eq!(dst.len(), n_cols);
    match dtype {
        GgmlType::F32 => {
            for (i, chunk) in raw_row[..n_cols * 4].chunks_exact(4).enumerate() {
                dst[i] = f32::from_le_bytes(chunk.try_into().unwrap()) * weight_scale;
            }
        }
        GgmlType::F16 => {
            for (i, chunk) in raw_row[..n_cols * 2].chunks_exact(2).enumerate() {
                let bits = u16::from_le_bytes(chunk.try_into().unwrap());
                dst[i] = fp16_to_f32(bits) * weight_scale;
            }
        }
        GgmlType::BF16 => {
            for (i, chunk) in raw_row[..n_cols * 2].chunks_exact(2).enumerate() {
                let bits = u16::from_le_bytes(chunk.try_into().unwrap());
                dst[i] = bf16_to_f32(bits) * weight_scale;
            }
        }
        GgmlType::Q8_0 => {
            let n_blocks = n_cols / 32;
            for b in 0..n_blocks {
                let blk = &raw_row[b * 34..(b + 1) * 34];
                let d = fp16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * weight_scale;
                let out_blk = &mut dst[b * 32..(b + 1) * 32];
                for j in 0..32 {
                    out_blk[j] = (blk[2 + j] as i8 as f32) * d;
                }
            }
        }
        GgmlType::Q4_0 => {
            let n_blocks = n_cols / 32;
            for b in 0..n_blocks {
                let blk = &raw_row[b * 18..(b + 1) * 18];
                let d = fp16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * weight_scale;
                let out_blk = &mut dst[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = blk[2 + j];
                    out_blk[j] = ((byte & 0x0F) as i32 - 8) as f32 * d;
                    out_blk[j + 16] = ((byte >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        GgmlType::Q5_0 => {
            debug_assert_eq!(n_cols % 32, 0);
            let n_blocks = n_cols / 32;
            for b in 0..n_blocks {
                let blk = &raw_row[b * 22..(b + 1) * 22];
                let d = fp16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * weight_scale;
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                let qs = &blk[6..22];
                let out_blk = &mut dst[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let xh_0 = (((qh >> j) << 4) & 0x10) as u8;
                    let xh_1 = ((qh >> (j + 12)) & 0x10) as u8;
                    let x0 = (((qs[j] & 0x0F) | xh_0) as i32) - 16;
                    let x1 = (((qs[j] >> 4) | xh_1) as i32) - 16;
                    out_blk[j] = (x0 as f32) * d;
                    out_blk[j + 16] = (x1 as f32) * d;
                }
            }
        }
        GgmlType::Q5_1 => {
            debug_assert_eq!(n_cols % 32, 0);
            let n_blocks = n_cols / 32;
            for b in 0..n_blocks {
                let blk = &raw_row[b * 24..(b + 1) * 24];
                let d = fp16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * weight_scale;
                let m = fp16_to_f32(u16::from_le_bytes([blk[2], blk[3]])) * weight_scale;
                let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
                let qs = &blk[8..24];
                let out_blk = &mut dst[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let xh_0 = (((qh >> j) << 4) & 0x10) as u8;
                    let xh_1 = ((qh >> (j + 12)) & 0x10) as u8;
                    let x0 = ((qs[j] & 0x0F) | xh_0) as i32;
                    let x1 = ((qs[j] >> 4) | xh_1) as i32;
                    out_blk[j] = (x0 as f32) * d + m;
                    out_blk[j + 16] = (x1 as f32) * d + m;
                }
            }
        }
        GgmlType::Q4_K => {
            debug_assert_eq!(n_cols % QK_K, 0);
            let n_blocks = n_cols / QK_K;
            for b in 0..n_blocks {
                let blk = &raw_row[b * 144..(b + 1) * 144];
                let d = fp16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * weight_scale;
                let min = fp16_to_f32(u16::from_le_bytes([blk[2], blk[3]])) * weight_scale;
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let out_blk = &mut dst[b * QK_K..(b + 1) * QK_K];
                for chunk in 0..4 {
                    let is = chunk * 2;
                    let q = &qs[chunk * 32..(chunk + 1) * 32];
                    let (sc1, m1_u8) = get_scale_min_k4(is, scales);
                    let d1 = d * (sc1 as f32);
                    let m1 = min * (m1_u8 as f32);
                    let (sc2, m2_u8) = get_scale_min_k4(is + 1, scales);
                    let d2 = d * (sc2 as f32);
                    let m2 = min * (m2_u8 as f32);
                    let y0 = chunk * 64;
                    for l in 0..32 {
                        out_blk[y0 + l] = d1 * ((q[l] & 0x0F) as f32) - m1;
                    }
                    for l in 0..32 {
                        out_blk[y0 + 32 + l] = d2 * ((q[l] >> 4) as f32) - m2;
                    }
                }
            }
        }
        GgmlType::Q5_K => {
            debug_assert_eq!(n_cols % QK_K, 0);
            let n_blocks = n_cols / QK_K;
            for b in 0..n_blocks {
                let blk = &raw_row[b * 176..(b + 1) * 176];
                let d = fp16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * weight_scale;
                let min = fp16_to_f32(u16::from_le_bytes([blk[2], blk[3]])) * weight_scale;
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let out_blk = &mut dst[b * QK_K..(b + 1) * QK_K];
                let mut u1: u8 = 1;
                let mut u2: u8 = 2;
                for chunk in 0..4 {
                    let is = chunk * 2;
                    let ql = &qs[chunk * 32..(chunk + 1) * 32];
                    let (sc1, m1_u8) = get_scale_min_k4(is, scales);
                    let d1 = d * (sc1 as f32);
                    let m1 = min * (m1_u8 as f32);
                    let (sc2, m2_u8) = get_scale_min_k4(is + 1, scales);
                    let d2 = d * (sc2 as f32);
                    let m2 = min * (m2_u8 as f32);
                    let y0 = chunk * 64;
                    for l in 0..32 {
                        let q = (ql[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                        out_blk[y0 + l] = d1 * (q as f32) - m1;
                    }
                    for l in 0..32 {
                        let q = (ql[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                        out_blk[y0 + 32 + l] = d2 * (q as f32) - m2;
                    }
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        GgmlType::Q6_K => {
            debug_assert_eq!(n_cols % QK_K, 0);
            let n_blocks = n_cols / QK_K;
            for b in 0..n_blocks {
                let blk = &raw_row[b * 210..(b + 1) * 210];
                let d = fp16_to_f32(u16::from_le_bytes([blk[208], blk[209]])) * weight_scale;
                let out_blk = &mut dst[b * QK_K..(b + 1) * QK_K];
                for half in 0..2 {
                    let ql = &blk[half * 64..half * 64 + 64];
                    let qh = &blk[128 + half * 32..128 + half * 32 + 32];
                    let sc = &blk[192 + half * 8..192 + half * 8 + 8];
                    let y = &mut out_blk[half * 128..half * 128 + 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) as i8) - 32;
                        let q2 = (((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i8) - 32;
                        let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8) - 32;
                        let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8) - 32;
                        y[l] = d * (sc[is] as i8 as f32) * (q1 as f32);
                        y[l + 32] = d * (sc[is + 2] as i8 as f32) * (q2 as f32);
                        y[l + 64] = d * (sc[is + 4] as i8 as f32) * (q3 as f32);
                        y[l + 96] = d * (sc[is + 6] as i8 as f32) * (q4 as f32);
                    }
                }
            }
        }
        GgmlType::IQ4_NL => {
            debug_assert_eq!(n_cols % 32, 0);
            let n_blocks = n_cols / 32;
            for b in 0..n_blocks {
                let blk = &raw_row[b * 18..(b + 1) * 18];
                let d = fp16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * weight_scale;
                let qs = &blk[2..18];
                let out_blk = &mut dst[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = qs[j];
                    out_blk[j] = d * (KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32);
                    out_blk[j + 16] = d * (KVALUES_IQ4NL[(byte >> 4) as usize] as f32);
                }
            }
        }
        GgmlType::IQ3_S => {
            debug_assert_eq!(n_cols % QK_K, 0);
            let n_blocks = n_cols / QK_K;
            for b in 0..n_blocks {
                let blk = &raw_row[b * 110..(b + 1) * 110];
                let d = fp16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * weight_scale;
                let qs_all = &blk[2..66];
                let qh_all = &blk[66..74];
                let signs_all = &blk[74..106];
                let scales = &blk[106..110];
                let out_blk = &mut dst[b * QK_K..(b + 1) * QK_K];
                for ib_pair in 0..4 {
                    let db1 = d * (1 + 2 * ((scales[ib_pair] & 0x0F) as i32)) as f32;
                    let db2 = d * (1 + 2 * ((scales[ib_pair] >> 4) as i32)) as f32;
                    let qh0 = qh_all[ib_pair * 2] as usize;
                    let qh1 = qh_all[ib_pair * 2 + 1] as usize;

                    let qs0 = &qs_all[ib_pair * 16..ib_pair * 16 + 8];
                    let sg0 = &signs_all[ib_pair * 8..ib_pair * 8 + 4];
                    let y0 = ib_pair * 64;
                    for l in 0..4 {
                        let idx1 = (qs0[2 * l] as usize) | ((qh0 << (8 - 2 * l)) & 256);
                        let idx2 = (qs0[2 * l + 1] as usize) | ((qh0 << (7 - 2 * l)) & 256);
                        let g1 = IQ3S_GRID[idx1].to_le_bytes();
                        let g2 = IQ3S_GRID[idx2].to_le_bytes();
                        let sign = sg0[l];
                        for j in 0..4 {
                            let s1 = if (sign & (1u8 << j)) != 0 { -1.0f32 } else { 1.0f32 };
                            let s2 = if (sign & (1u8 << (j + 4))) != 0 { -1.0f32 } else { 1.0f32 };
                            out_blk[y0 + l * 8 + j] = db1 * (g1[j] as f32) * s1;
                            out_blk[y0 + l * 8 + j + 4] = db1 * (g2[j] as f32) * s2;
                        }
                    }

                    let qs1 = &qs_all[ib_pair * 16 + 8..ib_pair * 16 + 16];
                    let sg1 = &signs_all[ib_pair * 8 + 4..ib_pair * 8 + 8];
                    let y1 = y0 + 32;
                    for l in 0..4 {
                        let idx1 = (qs1[2 * l] as usize) | ((qh1 << (8 - 2 * l)) & 256);
                        let idx2 = (qs1[2 * l + 1] as usize) | ((qh1 << (7 - 2 * l)) & 256);
                        let g1 = IQ3S_GRID[idx1].to_le_bytes();
                        let g2 = IQ3S_GRID[idx2].to_le_bytes();
                        let sign = sg1[l];
                        for j in 0..4 {
                            let s1 = if (sign & (1u8 << j)) != 0 { -1.0f32 } else { 1.0f32 };
                            let s2 = if (sign & (1u8 << (j + 4))) != 0 { -1.0f32 } else { 1.0f32 };
                            out_blk[y1 + l * 8 + j] = db2 * (g1[j] as f32) * s1;
                            out_blk[y1 + l * 8 + j + 4] = db2 * (g2[j] as f32) * s2;
                        }
                    }
                }
            }
        }
        GgmlType::IQ4_XS => {
            debug_assert_eq!(n_cols % QK_K, 0);
            let n_blocks = n_cols / QK_K;
            for b in 0..n_blocks {
                let blk = &raw_row[b * 136..(b + 1) * 136];
                let d = fp16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * weight_scale;
                let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
                let scales_l = &blk[4..8];
                let qs_all = &blk[8..136];
                let out_blk = &mut dst[b * QK_K..(b + 1) * QK_K];
                for ib in 0..8 {
                    let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
                        | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                    let dl = d * ((ls - 32) as f32);
                    let qs = &qs_all[ib * 16..(ib + 1) * 16];
                    let y = &mut out_blk[ib * 32..(ib + 1) * 32];
                    for j in 0..16 {
                        let byte = qs[j];
                        y[j] = dl * (KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32);
                        y[j + 16] = dl * (KVALUES_IQ4NL[(byte >> 4) as usize] as f32);
                    }
                }
            }
        }
        GgmlType::Q4_0RocmFp4 => {
            let n_blocks = n_cols / 32;
            for b in 0..n_blocks {
                let blk = &raw_row[b * 18..(b + 1) * 18];
                let s0 = ue4m3_to_f32(blk[16]) * weight_scale;
                let s1 = ue4m3_to_f32(blk[17]) * weight_scale;
                let out_blk = &mut dst[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = blk[j];
                    out_blk[j] = KVALUES_ROCMFP4[(byte & 0x0F) as usize] * s0;
                    out_blk[j + 16] = KVALUES_ROCMFP4[(byte >> 4) as usize] * s1;
                }
            }
        }
        GgmlType::Q4_0RocmFp4Fast => {
            let n_blocks = n_cols / 32;
            for b in 0..n_blocks {
                let blk = &raw_row[b * 17..(b + 1) * 17];
                let s = ue4m3_to_f32(blk[16]) * weight_scale;
                let out_blk = &mut dst[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = blk[j];
                    out_blk[j] = KVALUES_ROCMFP4[(byte & 0x0F) as usize] * s;
                    out_blk[j + 16] = KVALUES_ROCMFP4[(byte >> 4) as usize] * s;
                }
            }
        }
        GgmlType::AbyssQ4G32 => {
            debug_assert_eq!(n_cols % 32, 0);
            let n_blocks = n_cols / 32;
            for b in 0..n_blocks {
                let blk = &raw_row[b * 20..(b + 1) * 20];
                let d = fp16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * weight_scale;
                let m = fp16_to_f32(u16::from_le_bytes([blk[2], blk[3]])) * weight_scale;
                let qs = &blk[4..20];
                let out_blk = &mut dst[b * 32..(b + 1) * 32];
                for k in 0..16 {
                    let byte = qs[k];
                    out_blk[k] = d * ((byte & 0x0F) as f32) + m;
                    out_blk[k + 16] = d * ((byte >> 4) as f32) + m;
                }
            }
        }
        GgmlType::AbyssQ5G32 => {
            debug_assert_eq!(n_cols % 32, 0);
            let n_blocks = n_cols / 32;
            for b in 0..n_blocks {
                let blk = &raw_row[b * 24..(b + 1) * 24];
                let d = fp16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * weight_scale;
                let m = fp16_to_f32(u16::from_le_bytes([blk[2], blk[3]])) * weight_scale;
                let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
                let qs = &blk[8..24];
                let out_blk = &mut dst[b * 32..(b + 1) * 32];
                for j in 0..4 {
                    for byte_i in 0..4 {
                        let k = j * 4 + byte_i;
                        let byte = qs[k];
                        let hi_lo = ((qh >> (8 * byte_i + j)) & 1) << 4;
                        let hi_hi = ((qh >> (8 * byte_i + 4 + j)) & 1) << 4;
                        let q0 = ((byte & 0x0F) as u32) | hi_lo;
                        let q1 = ((byte >> 4) as u32) | hi_hi;
                        out_blk[k] = d * (q0 as f32) + m;
                        out_blk[k + 16] = d * (q1 as f32) + m;
                    }
                }
            }
        }
        GgmlType::AbyssQ4_128Z6 => {
            debug_assert_eq!(n_cols % 128, 0);
            let n_blocks = n_cols / 128;
            for b in 0..n_blocks {
                let blk = &raw_row[b * 72..(b + 1) * 72];
                let meta0 = u32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
                let meta1 = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
                let d_sup_h = ((meta0 >> 24) | ((meta1 >> 16) & 0xFF00)) as u16;
                let d_sup = fp16_to_f32(d_sup_h) * weight_scale;
                for sb in 0..4usize {
                    let dq = ((meta0 >> (6 * sb)) & 0x3F) as f32;
                    let zq = ((meta1 >> (6 * sb)) & 0x3F) as f32;
                    let d = d_sup * dq;
                    let m = -d * (zq * 0.25);
                    let qs = &blk[8 + sb * 16..8 + (sb + 1) * 16];
                    let out_sb = &mut dst[b * 128 + sb * 32..b * 128 + (sb + 1) * 32];
                    for k in 0..16 {
                        let byte = qs[k];
                        out_sb[k] = d * ((byte & 0x0F) as f32) + m;
                        out_sb[k + 16] = d * ((byte >> 4) as f32) + m;
                    }
                }
            }
        }
        GgmlType::AbyssQ5_128Z6 => {
            debug_assert_eq!(n_cols % 128, 0);
            let n_blocks = n_cols / 128;
            for b in 0..n_blocks {
                let blk = &raw_row[b * 88..(b + 1) * 88];
                let meta0 = u32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
                let meta1 = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
                let d_sup_h = ((meta0 >> 24) | ((meta1 >> 16) & 0xFF00)) as u16;
                let d_sup = fp16_to_f32(d_sup_h) * weight_scale;
                for sb in 0..4usize {
                    let dq = ((meta0 >> (6 * sb)) & 0x3F) as f32;
                    let zq = ((meta1 >> (6 * sb)) & 0x3F) as f32;
                    let d = d_sup * dq;
                    let m = -d * (zq * 0.5);
                    let qh = u32::from_le_bytes(
                        blk[8 + sb * 4..12 + sb * 4].try_into().unwrap(),
                    );
                    let qs = &blk[24 + sb * 16..24 + (sb + 1) * 16];
                    let out_sb = &mut dst[b * 128 + sb * 32..b * 128 + (sb + 1) * 32];
                    for j in 0..4 {
                        for byte_i in 0..4 {
                            let k = j * 4 + byte_i;
                            let byte = qs[k];
                            let hi_lo = ((qh >> (8 * byte_i + j)) & 1) << 4;
                            let hi_hi = ((qh >> (8 * byte_i + 4 + j)) & 1) << 4;
                            let q0 = ((byte & 0x0F) as u32) | hi_lo;
                            let q1 = ((byte >> 4) as u32) | hi_hi;
                            out_sb[k] = d * (q0 as f32) + m;
                            out_sb[k + 16] = d * (q1 as f32) + m;
                        }
                    }
                }
            }
        }
        GgmlType::GgmlNvFp4 => {
            debug_assert_eq!(n_cols % 64, 0);
            let n_blocks = n_cols / 64;
            for b in 0..n_blocks {
                let blk = &raw_row[b * 36..(b + 1) * 36];
                let ds = &blk[0..4];
                let qs = &blk[4..36];
                let out_blk = &mut dst[b * 64..(b + 1) * 64];
                for s in 0..4 {
                    let d = ggml_ue4m3_to_f32(ds[s]) * weight_scale;
                    let qsub = &qs[s * 8..(s + 1) * 8];
                    let ysub = &mut out_blk[s * 16..(s + 1) * 16];
                    for j in 0..8 {
                        let byte = qsub[j];
                        ysub[j] = (KVALUES_MXFP4[(byte & 0x0F) as usize] as f32) * d;
                        ysub[j + 8] = (KVALUES_MXFP4[(byte >> 4) as usize] as f32) * d;
                    }
                }
            }
        }
        GgmlType::NvFp4 => {
            debug_assert_eq!(n_cols % 128, 0);
            let n_blocks = n_cols / 128;
            for b in 0..n_blocks {
                let blk = &raw_row[b * 72..(b + 1) * 72];
                let scales = &blk[0..8];
                let qs = &blk[8..72];
                let out_blk = &mut dst[b * 128..(b + 1) * 128];
                for g in 0..8 {
                    let bs = fp8_e4m3fn_to_f32(scales[g]);
                    let qg = &qs[g * 8..(g + 1) * 8];
                    let og = &mut out_blk[g * 16..(g + 1) * 16];
                    for j in 0..8 {
                        let byte = qg[j];
                        og[2 * j] = (KVALUES_NVFP4_E2M1[(byte & 0x0F) as usize] * bs) * weight_scale;
                        og[2 * j + 1] = (KVALUES_NVFP4_E2M1[(byte >> 4) as usize] * bs) * weight_scale;
                    }
                }
            }
        }
        GgmlType::MxFp8 => {
            debug_assert_eq!(n_cols % 128, 0);
            let n_blocks = n_cols / 128;
            for b in 0..n_blocks {
                let blk = &raw_row[b * 132..(b + 1) * 132];
                let scales = &blk[0..4];
                let fp8 = &blk[4..132];
                let out_blk = &mut dst[b * 128..(b + 1) * 128];
                for g in 0..4 {
                    let bs = ue8m0_to_f32(scales[g]);
                    let fg = &fp8[g * 32..(g + 1) * 32];
                    let og = &mut out_blk[g * 32..(g + 1) * 32];
                    for j in 0..32 {
                        og[j] = (fp8_e4m3fn_to_f32(fg[j]) * bs) * weight_scale;
                    }
                }
            }
        }
        GgmlType::Q8_1 => unreachable!("Q8_1 is an internal activation type"),
    }
}

/// Fast specialized `IQ4_NL` row dequantizer (used by PLE n-gram gather hot path).
#[inline]
pub fn dequantize_iq4_nl_row(raw_row: &[u8], dst: &mut [f32]) {
    debug_assert_eq!(dst.len() % 32, 0);
    let n_blocks = dst.len() / 32;
    debug_assert_eq!(raw_row.len(), n_blocks * 18);
    for b in 0..n_blocks {
        let blk = &raw_row[b * 18..(b + 1) * 18];
        let d = fp16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        let out_blk = &mut dst[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let byte = qs[j];
            out_blk[j] = d * (KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32);
            out_blk[j + 16] = d * (KVALUES_IQ4NL[(byte >> 4) as usize] as f32);
        }
    }
}

pub fn quantize_row_q8_0_into(src: &[f32], dst: &mut [u8]) {
    let n_blocks = src.len() / 32;
    debug_assert_eq!(dst.len(), n_blocks * 34);
    for b in 0..n_blocks {
        let chunk = &src[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &v in chunk {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let d = amax / 127.0;
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let d_f16 = f32_to_fp16(d);
        let blk = &mut dst[b * 34..(b + 1) * 34];
        blk[0..2].copy_from_slice(&d_f16.to_le_bytes());
        for j in 0..32 {
            let q = (chunk[j] * id).round().clamp(-127.0, 127.0) as i8;
            blk[2 + j] = q as u8;
        }
    }
}

pub fn quantize_f32_to_q8_0(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % 32, 0);
    let mut out = vec![0u8; (src.len() / 32) * 34];
    quantize_row_q8_0_into(src, &mut out);
    out
}

/// Bit-exact CPU quantizer for `ABYSS_Q4_G32` (ID 102, 20 bytes / 32 elems = 5.0 bpw).
/// Matches `k_native_quantize_weights<QWEN4_TYPE_ABYSS_Q4_G32>` in `kernels/qwen4exp_native_quant.hip` bit-for-bit.
pub fn quantize_abyss_q4_g32_row(src: &[f32], dst: &mut [u8]) {
    assert_eq!(src.len() % 32, 0, "ABYSS_Q4_G32 requires K % 32 == 0");
    let n_blocks = src.len() / 32;
    assert_eq!(dst.len(), n_blocks * 20);
    for b in 0..n_blocks {
        let chunk = &src[b * 32..(b + 1) * 32];
        let mut vmin = chunk[0];
        let mut vmax = chunk[0];
        for &v in &chunk[1..] {
            if v < vmin {
                vmin = v;
            }
            if v > vmax {
                vmax = v;
            }
        }
        let m_h = f32_to_fp16_rne(vmin);
        let m_f = fp16_to_f32(m_h);
        let range = vmax - m_f;
        let d_h = f32_to_fp16_rne(if range > 0.0 { range / 15.0 } else { 0.0 });
        let d_f = fp16_to_f32(d_h);
        let invd = if d_f > 0.0 { 1.0 / d_f } else { 0.0 };

        let blk = &mut dst[b * 20..(b + 1) * 20];
        blk[0..2].copy_from_slice(&d_h.to_le_bytes());
        blk[2..4].copy_from_slice(&m_h.to_le_bytes());
        for k in 0..16 {
            let q0 = ((chunk[k] - m_f) * invd).round_ties_even().clamp(0.0, 15.0) as u8;
            let q1 = ((chunk[k + 16] - m_f) * invd).round_ties_even().clamp(0.0, 15.0) as u8;
            blk[4 + k] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
        }
    }
}

/// Bit-exact CPU quantizer for `ABYSS_Q5_G32` (ID 103, 24 bytes / 32 elems = 6.0 bpw).
/// Matches `k_native_quantize_weights<QWEN4_TYPE_ABYSS_Q5_G32>` in `kernels/qwen4exp_native_quant.hip` bit-for-bit.
pub fn quantize_abyss_q5_g32_row(src: &[f32], dst: &mut [u8]) {
    assert_eq!(src.len() % 32, 0, "ABYSS_Q5_G32 requires K % 32 == 0");
    let n_blocks = src.len() / 32;
    assert_eq!(dst.len(), n_blocks * 24);
    for b in 0..n_blocks {
        let chunk = &src[b * 32..(b + 1) * 32];
        let mut vmin = chunk[0];
        let mut vmax = chunk[0];
        for &v in &chunk[1..] {
            if v < vmin {
                vmin = v;
            }
            if v > vmax {
                vmax = v;
            }
        }
        let m_h = f32_to_fp16_rne(vmin);
        let m_f = fp16_to_f32(m_h);
        let range = vmax - m_f;
        let d_h = f32_to_fp16_rne(if range > 0.0 { range / 31.0 } else { 0.0 });
        let d_f = fp16_to_f32(d_h);
        let invd = if d_f > 0.0 { 1.0 / d_f } else { 0.0 };

        let blk = &mut dst[b * 24..(b + 1) * 24];
        blk[0..2].copy_from_slice(&d_h.to_le_bytes());
        blk[2..4].copy_from_slice(&m_h.to_le_bytes());
        let mut qh: u32 = 0;
        for j in 0..4 {
            for byte_i in 0..4 {
                let k = j * 4 + byte_i;
                let q0 = ((chunk[k] - m_f) * invd).round_ties_even().clamp(0.0, 31.0) as u8;
                let q1 = ((chunk[k + 16] - m_f) * invd).round_ties_even().clamp(0.0, 31.0) as u8;
                blk[8 + k] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                qh |= (((q0 >> 4) & 1) as u32) << (8 * byte_i + j);
                qh |= (((q1 >> 4) & 1) as u32) << (8 * byte_i + 4 + j);
            }
        }
        blk[4..8].copy_from_slice(&qh.to_le_bytes());
    }
}

/// Pairwise butterfly sum matching GPU `wave32_sum` (xor-16, xor-8, xor-4, xor-2, xor-1)
/// so CPU and GPU MSE+LS scale refitting produce identical bits.
#[inline]
fn wave32_pairwise_sum(vals: &[f32; 32]) -> f32 {
    let mut s16 = [0.0f32; 16];
    for i in 0..16 {
        s16[i] = vals[i] + vals[i + 16];
    }
    let mut s8 = [0.0f32; 8];
    for i in 0..8 {
        s8[i] = s16[i] + s16[i + 8];
    }
    let s4 = [s8[0] + s8[4], s8[1] + s8[5], s8[2] + s8[6], s8[3] + s8[7]];
    let s2 = [s4[0] + s4[2], s4[1] + s4[3]];
    s2[0] + s2[1]
}

#[inline]
fn fit_128z6_subblock(chunk: &[f32], nlev: f32) -> (f32, f32) {
    let mut xmin = chunk[0];
    let mut xmax = chunk[0];
    let mut v_arr = [0.0f32; 32];
    for i in 0..32 {
        let v = chunk[i];
        v_arr[i] = v;
        if v < xmin {
            xmin = v;
        }
        if v > xmax {
            xmax = v;
        }
    }
    let mid = 0.5f32 * (xmin + xmax);
    let half = 0.5f32 * (xmax - xmin);
    let xm = wave32_pairwise_sum(&v_arr) * (1.0f32 / 32.0f32);
    let mut vx = [0.0f32; 32];
    for i in 0..32 {
        vx[i] = v_arr[i] - xm;
    }

    let mut best_err = f32::MAX;
    let mut best_d = 0.0f32;
    let mut best_m = 0.0f32;
    let inv_nlev = 1.0f32 / nlev;

    for shrink in [1.00f32, 0.92f32, 0.84f32, 0.76f32] {
        let lo = mid - half * shrink;
        let hi = mid + half * shrink;
        let d0 = (hi - lo) * inv_nlev;
        let inv0 = if d0 > 0.0 { 1.0f32 / d0 } else { 0.0f32 };
        let mut qf = [0.0f32; 32];
        for i in 0..32 {
            qf[i] = ((v_arr[i] - lo) * inv0).round_ties_even().clamp(0.0, nlev);
        }
        let qm = wave32_pairwise_sum(&qf) * (1.0f32 / 32.0f32);
        let mut dq2 = [0.0f32; 32];
        let mut dqvx = [0.0f32; 32];
        for i in 0..32 {
            let dq = qf[i] - qm;
            dq2[i] = dq * dq;
            dqvx[i] = dq * vx[i];
        }
        let den = wave32_pairwise_sum(&dq2);
        let num = wave32_pairwise_sum(&dqvx);
        let d_ls = if den > 1e-12f32 {
            (num / den).max(0.0f32)
        } else {
            0.0f32
        };
        let m_ls = (xm - d_ls * qm).min(0.0f32);
        let mut diff2 = [0.0f32; 32];
        for i in 0..32 {
            let diff = qf[i].mul_add(d_ls, m_ls) - v_arr[i];
            diff2[i] = diff * diff;
        }
        let err = wave32_pairwise_sum(&diff2);
        if err < best_err {
            best_err = err;
            best_d = d_ls;
            best_m = m_ls;
        }
    }
    (best_d, best_m)
}

/// Bit-exact CPU MSE+LS quantizer for `ABYSS_Q4_128Z6` (ID 104, 72 bytes / 128 elems = 4.50 bpw).
/// Matches `k_native_quantize_weights_128z6<QWEN4_TYPE_ABYSS_Q4_128Z6>` bit-for-bit.
pub fn quantize_abyss_q4_128z6_row(src: &[f32], dst: &mut [u8]) {
    assert_eq!(src.len() % 128, 0, "ABYSS_Q4_128Z6 requires K % 128 == 0");
    let n_blocks = src.len() / 128;
    assert_eq!(dst.len(), n_blocks * 72);
    for b in 0..n_blocks {
        let blk_src = &src[b * 128..(b + 1) * 128];
        let mut d_sub = [0.0f32; 4];
        let mut m_sub = [0.0f32; 4];
        for sb in 0..4 {
            let (ds, ms) = fit_128z6_subblock(&blk_src[sb * 32..(sb + 1) * 32], 15.0);
            d_sub[sb] = ds;
            m_sub[sb] = ms;
        }
        let d_max = d_sub[0].max(d_sub[1]).max(d_sub[2].max(d_sub[3]));
        let d_sup_h = f32_to_fp16_rne(d_max * (1.0f32 / 63.0f32));
        let d_sup = fp16_to_f32(d_sup_h);

        let blk = &mut dst[b * 72..(b + 1) * 72];
        let mut dq_u = [0u32; 4];
        let mut zq_u = [0u32; 4];
        for sb in 0..4 {
            let dq = if d_sup > 0.0 {
                (d_sub[sb] / d_sup).round_ties_even().clamp(0.0, 63.0) as u32
            } else {
                0
            };
            let d_q = d_sup * (dq as f32);
            let zq = if d_q > 0.0 {
                ((-m_sub[sb] / d_q) * 4.0).round_ties_even().clamp(0.0, 63.0) as u32
            } else {
                0
            };
            dq_u[sb] = dq;
            zq_u[sb] = zq;
            let m_q = -d_q * ((zq as f32) * 0.25f32);
            let invd = if d_q > 0.0 { 1.0f32 / d_q } else { 0.0f32 };
            let sub_src = &blk_src[sb * 32..(sb + 1) * 32];
            let qs = &mut blk[8 + sb * 16..8 + (sb + 1) * 16];
            for k in 0..16 {
                let q0 = ((sub_src[k] - m_q) * invd).round_ties_even().clamp(0.0, 15.0) as u8;
                let q1 = ((sub_src[k + 16] - m_q) * invd).round_ties_even().clamp(0.0, 15.0) as u8;
                qs[k] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
            }
        }
        let meta0 = dq_u[0]
            | (dq_u[1] << 6)
            | (dq_u[2] << 12)
            | (dq_u[3] << 18)
            | (((d_sup_h & 0x00FF) as u32) << 24);
        let meta1 = zq_u[0]
            | (zq_u[1] << 6)
            | (zq_u[2] << 12)
            | (zq_u[3] << 18)
            | (((d_sup_h & 0xFF00) as u32) << 16);
        blk[0..4].copy_from_slice(&meta0.to_le_bytes());
        blk[4..8].copy_from_slice(&meta1.to_le_bytes());
    }
}

/// Bit-exact CPU MSE+LS quantizer for `ABYSS_Q5_128Z6` (ID 105, 88 bytes / 128 elems = 5.50 bpw).
/// Matches `k_native_quantize_weights_128z6<QWEN4_TYPE_ABYSS_Q5_128Z6>` bit-for-bit.
pub fn quantize_abyss_q5_128z6_row(src: &[f32], dst: &mut [u8]) {
    assert_eq!(src.len() % 128, 0, "ABYSS_Q5_128Z6 requires K % 128 == 0");
    let n_blocks = src.len() / 128;
    assert_eq!(dst.len(), n_blocks * 88);
    for b in 0..n_blocks {
        let blk_src = &src[b * 128..(b + 1) * 128];
        let mut d_sub = [0.0f32; 4];
        let mut m_sub = [0.0f32; 4];
        for sb in 0..4 {
            let (ds, ms) = fit_128z6_subblock(&blk_src[sb * 32..(sb + 1) * 32], 31.0);
            d_sub[sb] = ds;
            m_sub[sb] = ms;
        }
        let d_max = d_sub[0].max(d_sub[1]).max(d_sub[2].max(d_sub[3]));
        let d_sup_h = f32_to_fp16_rne(d_max * (1.0f32 / 63.0f32));
        let d_sup = fp16_to_f32(d_sup_h);

        let blk = &mut dst[b * 88..(b + 1) * 88];
        let mut dq_u = [0u32; 4];
        let mut zq_u = [0u32; 4];
        for sb in 0..4 {
            let dq = if d_sup > 0.0 {
                (d_sub[sb] / d_sup).round_ties_even().clamp(0.0, 63.0) as u32
            } else {
                0
            };
            let d_q = d_sup * (dq as f32);
            let zq = if d_q > 0.0 {
                ((-m_sub[sb] / d_q) * 2.0).round_ties_even().clamp(0.0, 63.0) as u32
            } else {
                0
            };
            dq_u[sb] = dq;
            zq_u[sb] = zq;
            let m_q = -d_q * ((zq as f32) * 0.5f32);
            let invd = if d_q > 0.0 { 1.0f32 / d_q } else { 0.0f32 };
            let sub_src = &blk_src[sb * 32..(sb + 1) * 32];
            let mut qh: u32 = 0;
            for j in 0..4 {
                for byte_i in 0..4 {
                    let k = j * 4 + byte_i;
                    let q0 = ((sub_src[k] - m_q) * invd).round_ties_even().clamp(0.0, 31.0) as u8;
                    let q1 =
                        ((sub_src[k + 16] - m_q) * invd).round_ties_even().clamp(0.0, 31.0) as u8;
                    blk[24 + sb * 16 + k] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                    qh |= (((q0 >> 4) & 1) as u32) << (8 * byte_i + j);
                    qh |= (((q1 >> 4) & 1) as u32) << (8 * byte_i + 4 + j);
                }
            }
            blk[8 + sb * 4..12 + sb * 4].copy_from_slice(&qh.to_le_bytes());
        }
        let meta0 = dq_u[0]
            | (dq_u[1] << 6)
            | (dq_u[2] << 12)
            | (dq_u[3] << 18)
            | (((d_sup_h & 0x00FF) as u32) << 24);
        let meta1 = zq_u[0]
            | (zq_u[1] << 6)
            | (zq_u[2] << 12)
            | (zq_u[3] << 18)
            | (((d_sup_h & 0xFF00) as u32) << 16);
        blk[0..4].copy_from_slice(&meta0.to_le_bytes());
        blk[4..8].copy_from_slice(&meta1.to_le_bytes());
    }
}

/// Importance-weighted MSE + closed-form least-squares 32-element sub-block fitter for offline
/// `--imatrix` packing. Uses FP64 accumulators to prevent cancellation across wide activation
/// variance ranges `sigma_k = max(in_sum2[k] / count, eps)`.
#[inline]
fn fit_subblock_weighted(
    chunk: &[f32],
    weights: &[f32],
    nlev: f64,
    require_nonpos_m: bool,
) -> (f32, f32) {
    let mut xmin = chunk[0] as f64;
    let mut xmax = chunk[0] as f64;
    let mut w_sum = 0.0f64;
    let mut wx_sum = 0.0f64;
    let mut w_arr = [0.0f64; 32];
    for i in 0..32 {
        let v = chunk[i] as f64;
        let w = (weights[i] as f64).max(0.0);
        w_arr[i] = w;
        w_sum += w;
        wx_sum += w * v;
        if v < xmin {
            xmin = v;
        }
        if v > xmax {
            xmax = v;
        }
    }
    if !w_sum.is_finite() || w_sum <= 1e-24 {
        return fit_128z6_subblock(chunk, nlev as f32);
    }
    let xm = wx_sum / w_sum;
    let mid = 0.5 * (xmin + xmax);
    let half = 0.5 * (xmax - xmin);
    let inv_nlev = 1.0 / nlev;

    let solve_ls = |qf: &[f64; 32]| -> (f64, f64, f64) {
        let mut wq_sum = 0.0f64;
        for i in 0..32 {
            wq_sum += w_arr[i] * qf[i];
        }
        let qm = wq_sum / w_sum;
        let mut den = 0.0f64;
        let mut num = 0.0f64;
        for i in 0..32 {
            let dq = qf[i] - qm;
            let dx = (chunk[i] as f64) - xm;
            let wdq = w_arr[i] * dq;
            den += wdq * dq;
            num += wdq * dx;
        }
        let mut d_ls = if den > 1e-20 { (num / den).max(0.0) } else { 0.0 };
        let mut m_ls = xm - d_ls * qm;
        if require_nonpos_m && m_ls > 0.0 {
            m_ls = 0.0;
            let mut den0 = 0.0f64;
            let mut num0 = 0.0f64;
            for i in 0..32 {
                let wq = w_arr[i] * qf[i];
                den0 += wq * qf[i];
                num0 += wq * (chunk[i] as f64);
            }
            d_ls = if den0 > 1e-20 { (num0 / den0).max(0.0) } else { 0.0 };
        }
        let mut err = 0.0f64;
        for i in 0..32 {
            let diff = qf[i] * d_ls + m_ls - (chunk[i] as f64);
            err += w_arr[i] * diff * diff;
        }
        (d_ls, m_ls, err)
    };

    let mut best_err = f64::MAX;
    let mut best_d = 0.0f64;
    let mut best_m = 0.0f64;
    for shrink in [1.00f64, 0.92, 0.84, 0.76, 0.68] {
        let lo = mid - half * shrink;
        let hi = mid + half * shrink;
        let d0 = (hi - lo) * inv_nlev;
        let inv0 = if d0 > 0.0 { 1.0 / d0 } else { 0.0 };
        let mut qf = [0.0f64; 32];
        for i in 0..32 {
            qf[i] = (((chunk[i] as f64) - lo) * inv0)
                .round_ties_even()
                .clamp(0.0, nlev);
        }
        let (d_ls, m_ls, err) = solve_ls(&qf);
        if err < best_err {
            best_err = err;
            best_d = d_ls;
            best_m = m_ls;
        }
    }

    // One coordinate-descent refinement step from best (d, m)
    if best_d > 0.0 {
        let invd = 1.0 / best_d;
        let mut qf = [0.0f64; 32];
        for i in 0..32 {
            qf[i] = (((chunk[i] as f64) - best_m) * invd)
                .round_ties_even()
                .clamp(0.0, nlev);
        }
        let (d_ls, m_ls, err) = solve_ls(&qf);
        if err < best_err {
            best_d = d_ls;
            best_m = m_ls;
        }
    }

    (best_d as f32, best_m as f32)
}

/// Importance-weighted MSE+LS CPU quantizer for `ABYSS_Q4_G32` (ID 102).
pub fn quantize_abyss_q4_g32_row_weighted(src: &[f32], weights: &[f32], dst: &mut [u8]) {
    assert_eq!(src.len() % 32, 0, "ABYSS_Q4_G32 requires K % 32 == 0");
    assert_eq!(weights.len(), src.len());
    let n_blocks = src.len() / 32;
    assert_eq!(dst.len(), n_blocks * 20);
    for b in 0..n_blocks {
        let chunk = &src[b * 32..(b + 1) * 32];
        let w_chunk = &weights[b * 32..(b + 1) * 32];
        let (d_raw, m_raw) = fit_subblock_weighted(chunk, w_chunk, 15.0, false);
        let d_h = f32_to_fp16_rne(d_raw);
        let m_h = f32_to_fp16_rne(m_raw);
        let d_f = fp16_to_f32(d_h);
        let m_f = fp16_to_f32(m_h);
        let invd = if d_f > 0.0 { 1.0 / d_f } else { 0.0 };

        let blk = &mut dst[b * 20..(b + 1) * 20];
        blk[0..2].copy_from_slice(&d_h.to_le_bytes());
        blk[2..4].copy_from_slice(&m_h.to_le_bytes());
        for k in 0..16 {
            let q0 = ((chunk[k] - m_f) * invd).round_ties_even().clamp(0.0, 15.0) as u8;
            let q1 = ((chunk[k + 16] - m_f) * invd).round_ties_even().clamp(0.0, 15.0) as u8;
            blk[4 + k] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
        }
    }
}

/// Importance-weighted MSE+LS CPU quantizer for `ABYSS_Q5_G32` (ID 103).
pub fn quantize_abyss_q5_g32_row_weighted(src: &[f32], weights: &[f32], dst: &mut [u8]) {
    assert_eq!(src.len() % 32, 0, "ABYSS_Q5_G32 requires K % 32 == 0");
    assert_eq!(weights.len(), src.len());
    let n_blocks = src.len() / 32;
    assert_eq!(dst.len(), n_blocks * 24);
    for b in 0..n_blocks {
        let chunk = &src[b * 32..(b + 1) * 32];
        let w_chunk = &weights[b * 32..(b + 1) * 32];
        let (d_raw, m_raw) = fit_subblock_weighted(chunk, w_chunk, 31.0, false);
        let d_h = f32_to_fp16_rne(d_raw);
        let m_h = f32_to_fp16_rne(m_raw);
        let d_f = fp16_to_f32(d_h);
        let m_f = fp16_to_f32(m_h);
        let invd = if d_f > 0.0 { 1.0 / d_f } else { 0.0 };

        let blk = &mut dst[b * 24..(b + 1) * 24];
        blk[0..2].copy_from_slice(&d_h.to_le_bytes());
        blk[2..4].copy_from_slice(&m_h.to_le_bytes());
        let mut qh: u32 = 0;
        for j in 0..4 {
            for byte_i in 0..4 {
                let k = j * 4 + byte_i;
                let q0 = ((chunk[k] - m_f) * invd).round_ties_even().clamp(0.0, 31.0) as u8;
                let q1 = ((chunk[k + 16] - m_f) * invd).round_ties_even().clamp(0.0, 31.0) as u8;
                blk[8 + k] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                qh |= (((q0 >> 4) & 1) as u32) << (8 * byte_i + j);
                qh |= (((q1 >> 4) & 1) as u32) << (8 * byte_i + 4 + j);
            }
        }
        blk[4..8].copy_from_slice(&qh.to_le_bytes());
    }
}

/// Importance-weighted MSE+LS CPU quantizer for `ABYSS_Q4_128Z6` (ID 104, 4.50 bpw).
pub fn quantize_abyss_q4_128z6_row_weighted(src: &[f32], weights: &[f32], dst: &mut [u8]) {
    assert_eq!(src.len() % 128, 0, "ABYSS_Q4_128Z6 requires K % 128 == 0");
    assert_eq!(weights.len(), src.len());
    let n_blocks = src.len() / 128;
    assert_eq!(dst.len(), n_blocks * 72);
    for b in 0..n_blocks {
        let blk_src = &src[b * 128..(b + 1) * 128];
        let blk_w = &weights[b * 128..(b + 1) * 128];
        let mut d_sub = [0.0f32; 4];
        let mut m_sub = [0.0f32; 4];
        for sb in 0..4 {
            let (ds, ms) = fit_subblock_weighted(
                &blk_src[sb * 32..(sb + 1) * 32],
                &blk_w[sb * 32..(sb + 1) * 32],
                15.0,
                true,
            );
            d_sub[sb] = ds;
            m_sub[sb] = ms;
        }
        let d_max = d_sub[0].max(d_sub[1]).max(d_sub[2].max(d_sub[3]));
        let d_sup_h = f32_to_fp16_rne(d_max * (1.0f32 / 63.0f32));
        let d_sup = fp16_to_f32(d_sup_h);

        let blk = &mut dst[b * 72..(b + 1) * 72];
        let mut dq_u = [0u32; 4];
        let mut zq_u = [0u32; 4];
        for sb in 0..4 {
            let dq = if d_sup > 0.0 {
                (d_sub[sb] / d_sup).round_ties_even().clamp(0.0, 63.0) as u32
            } else {
                0
            };
            let d_q = d_sup * (dq as f32);
            let zq = if d_q > 0.0 {
                ((-m_sub[sb] / d_q) * 4.0).round_ties_even().clamp(0.0, 63.0) as u32
            } else {
                0
            };
            dq_u[sb] = dq;
            zq_u[sb] = zq;
            let m_q = -d_q * ((zq as f32) * 0.25f32);
            let invd = if d_q > 0.0 { 1.0f32 / d_q } else { 0.0f32 };
            let sub_src = &blk_src[sb * 32..(sb + 1) * 32];
            let qs = &mut blk[8 + sb * 16..8 + (sb + 1) * 16];
            for k in 0..16 {
                let q0 = ((sub_src[k] - m_q) * invd).round_ties_even().clamp(0.0, 15.0) as u8;
                let q1 = ((sub_src[k + 16] - m_q) * invd).round_ties_even().clamp(0.0, 15.0) as u8;
                qs[k] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
            }
        }
        let meta0 = dq_u[0]
            | (dq_u[1] << 6)
            | (dq_u[2] << 12)
            | (dq_u[3] << 18)
            | (((d_sup_h & 0x00FF) as u32) << 24);
        let meta1 = zq_u[0]
            | (zq_u[1] << 6)
            | (zq_u[2] << 12)
            | (zq_u[3] << 18)
            | (((d_sup_h & 0xFF00) as u32) << 16);
        blk[0..4].copy_from_slice(&meta0.to_le_bytes());
        blk[4..8].copy_from_slice(&meta1.to_le_bytes());
    }
}

/// Importance-weighted MSE+LS CPU quantizer for `ABYSS_Q5_128Z6` (ID 105, 5.50 bpw).
pub fn quantize_abyss_q5_128z6_row_weighted(src: &[f32], weights: &[f32], dst: &mut [u8]) {
    assert_eq!(src.len() % 128, 0, "ABYSS_Q5_128Z6 requires K % 128 == 0");
    assert_eq!(weights.len(), src.len());
    let n_blocks = src.len() / 128;
    assert_eq!(dst.len(), n_blocks * 88);
    for b in 0..n_blocks {
        let blk_src = &src[b * 128..(b + 1) * 128];
        let blk_w = &weights[b * 128..(b + 1) * 128];
        let mut d_sub = [0.0f32; 4];
        let mut m_sub = [0.0f32; 4];
        for sb in 0..4 {
            let (ds, ms) = fit_subblock_weighted(
                &blk_src[sb * 32..(sb + 1) * 32],
                &blk_w[sb * 32..(sb + 1) * 32],
                31.0,
                true,
            );
            d_sub[sb] = ds;
            m_sub[sb] = ms;
        }
        let d_max = d_sub[0].max(d_sub[1]).max(d_sub[2].max(d_sub[3]));
        let d_sup_h = f32_to_fp16_rne(d_max * (1.0f32 / 63.0f32));
        let d_sup = fp16_to_f32(d_sup_h);

        let blk = &mut dst[b * 88..(b + 1) * 88];
        let mut dq_u = [0u32; 4];
        let mut zq_u = [0u32; 4];
        for sb in 0..4 {
            let dq = if d_sup > 0.0 {
                (d_sub[sb] / d_sup).round_ties_even().clamp(0.0, 63.0) as u32
            } else {
                0
            };
            let d_q = d_sup * (dq as f32);
            let zq = if d_q > 0.0 {
                ((-m_sub[sb] / d_q) * 2.0).round_ties_even().clamp(0.0, 63.0) as u32
            } else {
                0
            };
            dq_u[sb] = dq;
            zq_u[sb] = zq;
            let m_q = -d_q * ((zq as f32) * 0.5f32);
            let invd = if d_q > 0.0 { 1.0f32 / d_q } else { 0.0f32 };
            let sub_src = &blk_src[sb * 32..(sb + 1) * 32];
            let mut qh: u32 = 0;
            for j in 0..4 {
                for byte_i in 0..4 {
                    let k = j * 4 + byte_i;
                    let q0 = ((sub_src[k] - m_q) * invd).round_ties_even().clamp(0.0, 31.0) as u8;
                    let q1 =
                        ((sub_src[k + 16] - m_q) * invd).round_ties_even().clamp(0.0, 31.0) as u8;
                    blk[24 + sb * 16 + k] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                    qh |= (((q0 >> 4) & 1) as u32) << (8 * byte_i + j);
                    qh |= (((q1 >> 4) & 1) as u32) << (8 * byte_i + 4 + j);
                }
            }
            blk[8 + sb * 4..12 + sb * 4].copy_from_slice(&qh.to_le_bytes());
        }
        let meta0 = dq_u[0]
            | (dq_u[1] << 6)
            | (dq_u[2] << 12)
            | (dq_u[3] << 18)
            | (((d_sup_h & 0x00FF) as u32) << 24);
        let meta1 = zq_u[0]
            | (zq_u[1] << 6)
            | (zq_u[2] << 12)
            | (zq_u[3] << 18)
            | (((d_sup_h & 0xFF00) as u32) << 16);
        blk[0..4].copy_from_slice(&meta0.to_le_bytes());
        blk[4..8].copy_from_slice(&meta1.to_le_bytes());
    }
}

/// CPU `IQ4_NL` row quantizer (18 bytes / 32 elems, nearest `KVALUES_IQ4NL` non-linear level).
pub fn quantize_iq4_nl_row(src: &[f32], dst: &mut [u8]) {
    assert_eq!(src.len() % 32, 0, "IQ4_NL requires K % 32 == 0");
    let n_blocks = src.len() / 32;
    assert_eq!(dst.len(), n_blocks * 18);
    for b in 0..n_blocks {
        let chunk = &src[b * 32..(b + 1) * 32];
        let mut max_abs = 0.0f32;
        let mut amax = 0.0f32;
        for &v in chunk {
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
                amax = v;
            }
        }
        // Match ggml-quants.c `quantize_row_iq4_nl_ref`: d = amax / -127.0
        let d = amax / (KVALUES_IQ4NL[0] as f32);
        let d_h = f32_to_fp16_rne(d);
        let d_f = fp16_to_f32(d_h);
        let id = if d_f != 0.0 { 1.0 / d_f } else { 0.0 };

        let best_idx = |v: f32| -> u8 {
            let x = v * id;
            let mut best = 0u8;
            let mut best_err = f32::MAX;
            for (i, &kv) in KVALUES_IQ4NL.iter().enumerate() {
                let err = (x - (kv as f32)).abs();
                if err < best_err {
                    best_err = err;
                    best = i as u8;
                }
            }
            best
        };

        let blk = &mut dst[b * 18..(b + 1) * 18];
        blk[0..2].copy_from_slice(&d_h.to_le_bytes());
        for k in 0..16 {
            let lo = best_idx(chunk[k]);
            let hi = best_idx(chunk[k + 16]);
            blk[2 + k] = (lo & 0x0F) | ((hi & 0x0F) << 4);
        }
    }
}

/// Generic CPU row quantizer from FP32 into `F32`, `F16`, `BF16`, `Q8_0`, `IQ4_NL`,
/// `ABYSS_Q4_G32`, or `ABYSS_Q5_G32`.
pub fn quantize_row_from_f32(src: &[f32], dtype: GgmlType, dst: &mut [u8]) -> Result<(), String> {
    let expected = dtype.row_bytes(src.len());
    if src.len() % dtype.block_elements() != 0 || dst.len() != expected {
        return Err(format!(
            "quantize_row_from_f32({}): src len {} / dst len {} (expected {})",
            dtype.name(),
            src.len(),
            dst.len(),
            expected
        ));
    }
    match dtype {
        GgmlType::F32 => {
            for (i, &v) in src.iter().enumerate() {
                dst[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
            }
            Ok(())
        }
        GgmlType::F16 => {
            for (i, &v) in src.iter().enumerate() {
                dst[i * 2..(i + 1) * 2].copy_from_slice(&f32_to_fp16_rne(v).to_le_bytes());
            }
            Ok(())
        }
        GgmlType::BF16 => {
            for (i, &v) in src.iter().enumerate() {
                dst[i * 2..(i + 1) * 2].copy_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
            }
            Ok(())
        }
        GgmlType::Q8_0 => {
            quantize_row_q8_0_into(src, dst);
            Ok(())
        }
        GgmlType::IQ4_NL => {
            quantize_iq4_nl_row(src, dst);
            Ok(())
        }
        GgmlType::AbyssQ4G32 => {
            quantize_abyss_q4_g32_row(src, dst);
            Ok(())
        }
        GgmlType::AbyssQ5G32 => {
            quantize_abyss_q5_g32_row(src, dst);
            Ok(())
        }
        GgmlType::AbyssQ4_128Z6 => {
            quantize_abyss_q4_128z6_row(src, dst);
            Ok(())
        }
        GgmlType::AbyssQ5_128Z6 => {
            quantize_abyss_q5_128z6_row(src, dst);
            Ok(())
        }
        other => Err(format!("CPU quantize_row_from_f32 not implemented for {}", other.name())),
    }
}

/// Optional imatrix-weighted variant of [`quantize_row_from_f32`].
/// When `imatrix` is `None`, delegates identically to [`quantize_row_from_f32`].
/// When `imatrix` is `Some(w)`, applies per-channel importance-weighted MSE+LS scale refitting
/// for all 4 Abyss-Native formats (`ABYSS_Q4_G32`, `ABYSS_Q5_G32`, `ABYSS_Q4_128Z6`, `ABYSS_Q5_128Z6`).
pub fn quantize_row_from_f32_weighted(
    src: &[f32],
    imatrix: Option<&[f32]>,
    dtype: GgmlType,
    dst: &mut [u8],
) -> Result<(), String> {
    let Some(w) = imatrix else {
        return quantize_row_from_f32(src, dtype, dst);
    };
    if w.len() != src.len() {
        return Err(format!(
            "quantize_row_from_f32_weighted({}): imatrix len {} != src len {}",
            dtype.name(),
            w.len(),
            src.len()
        ));
    }
    let expected = dtype.row_bytes(src.len());
    if src.len() % dtype.block_elements() != 0 || dst.len() != expected {
        return Err(format!(
            "quantize_row_from_f32_weighted({}): src len {} / dst len {} (expected {})",
            dtype.name(),
            src.len(),
            dst.len(),
            expected
        ));
    }
    match dtype {
        GgmlType::AbyssQ4G32 => {
            quantize_abyss_q4_g32_row_weighted(src, w, dst);
            Ok(())
        }
        GgmlType::AbyssQ5G32 => {
            quantize_abyss_q5_g32_row_weighted(src, w, dst);
            Ok(())
        }
        GgmlType::AbyssQ4_128Z6 => {
            quantize_abyss_q4_128z6_row_weighted(src, w, dst);
            Ok(())
        }
        GgmlType::AbyssQ5_128Z6 => {
            quantize_abyss_q5_128z6_row_weighted(src, w, dst);
            Ok(())
        }
        _ => quantize_row_from_f32(src, dtype, dst),
    }
}

pub fn quantize_row_q8_1_blocks(src: &[f32], dst: &mut [BlockQ8_1]) {
    let n_blocks = src.len() / 32;
    debug_assert_eq!(dst.len(), n_blocks);
    for b in 0..n_blocks {
        let chunk = &src[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &v in chunk {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let d = amax / 127.0;
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let mut qs = [0i32; 8];
        let mut sum_q = 0i32;
        for g in 0..8 {
            let q0 = (chunk[g * 4] * id).round().clamp(-127.0, 127.0) as i8 as i32;
            let q1 = (chunk[g * 4 + 1] * id).round().clamp(-127.0, 127.0) as i8 as i32;
            let q2 = (chunk[g * 4 + 2] * id).round().clamp(-127.0, 127.0) as i8 as i32;
            let q3 = (chunk[g * 4 + 3] * id).round().clamp(-127.0, 127.0) as i8 as i32;
            sum_q += q0 + q1 + q2 + q3;
            qs[g] = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
        }
        dst[b] = BlockQ8_1 {
            d: f32_to_fp16(d),
            s: f32_to_fp16(d * (sum_q as f32)),
            qs,
        };
    }
}

#[inline]
pub fn dot_q8_0_f32(q8_row: &[u8], query: &[f32]) -> f32 {
    let n_blocks = query.len() / 32;
    let mut sum = 0.0f32;
    for b in 0..n_blocks {
        let blk = &q8_row[b * 34..(b + 1) * 34];
        let d = fp16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let q_blk = &query[b * 32..(b + 1) * 32];
        let mut bsum = 0.0f32;
        for j in 0..32 {
            bsum = (blk[2 + j] as i8 as f32).mul_add(q_blk[j], bsum);
        }
        sum = d.mul_add(bsum, sum);
    }
    sum
}

#[inline]
pub fn mad_q8_0_f32(q8_row: &[u8], weight: f32, out: &mut [f32]) {
    let n_blocks = out.len() / 32;
    for b in 0..n_blocks {
        let blk = &q8_row[b * 34..(b + 1) * 34];
        let scale = fp16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * weight;
        let out_blk = &mut out[b * 32..(b + 1) * 32];
        for j in 0..32 {
            out_blk[j] = (blk[2 + j] as i8 as f32).mul_add(scale, out_blk[j]);
        }
    }
}

#[inline]
pub fn dot_f16_f32(f16_row: &[u16], query: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..query.len() {
        sum = fp16_to_f32(f16_row[i]).mul_add(query[i], sum);
    }
    sum
}

#[inline]
pub fn mad_f16_f32(f16_row: &[u16], weight: f32, out: &mut [f32]) {
    for i in 0..out.len() {
        out[i] = fp16_to_f32(f16_row[i]).mul_add(weight, out[i]);
    }
}

pub fn quantize_f32_to_rocmfp4_fast(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % 32, 0);
    let n_blocks = src.len() / 32;
    let mut out = vec![0u8; n_blocks * 17];
    for b in 0..n_blocks {
        let chunk = &src[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &v in chunk {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let target_scale = amax / 10.0;
        let e_byte = f32_to_ue4m3(target_scale);
        let scale = ue4m3_to_f32(e_byte);
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };

        let encode_nibble = |v: f32| -> u8 {
            let scaled = v * inv_scale;
            let mut best_idx = 0u8;
            let mut best_err = f32::MAX;
            for (idx, &kv) in KVALUES_ROCMFP4.iter().enumerate() {
                let err = (scaled - kv).abs();
                if err < best_err {
                    best_err = err;
                    best_idx = idx as u8;
                }
            }
            best_idx
        };

        let blk = &mut out[b * 17..(b + 1) * 17];
        for j in 0..16 {
            let lo = encode_nibble(chunk[j]);
            let hi = encode_nibble(chunk[j + 16]);
            blk[j] = (lo & 0x0F) | ((hi & 0x0F) << 4);
        }
        blk[16] = e_byte;
    }
    out
}

pub fn gemm_quant_f32(
    weights_raw: &[u8],
    dtype: GgmlType,
    weight_scale: f32,
    bias: Option<&[f32]>,
    acts: &[f32],
    out: &mut [f32],
    n_cols: usize,
    n_rows: usize,
    m_tokens: usize,
) {
    debug_assert_eq!(acts.len(), m_tokens * n_cols);
    debug_assert_eq!(out.len(), m_tokens * n_rows);
    let row_bytes = dtype.row_bytes(n_cols);
    debug_assert_eq!(weights_raw.len(), n_rows * row_bytes);

    match dtype {
        GgmlType::Q8_0 => {
            let n_blocks = n_cols / 32;
            for r in 0..n_rows {
                let w_row = &weights_raw[r * row_bytes..(r + 1) * row_bytes];
                let b_val = bias.map(|b| b[r]).unwrap_or(0.0);
                for m in 0..m_tokens {
                    let a_row = &acts[m * n_cols..(m + 1) * n_cols];
                    let mut sum = 0.0f32;
                    for b in 0..n_blocks {
                        let blk = &w_row[b * 34..(b + 1) * 34];
                        let d = fp16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                        let a_blk = &a_row[b * 32..(b + 1) * 32];
                        let mut bsum = 0.0f32;
                        for j in 0..32 {
                            bsum = (blk[2 + j] as i8 as f32).mul_add(a_blk[j], bsum);
                        }
                        sum = d.mul_add(bsum, sum);
                    }
                    out[m * n_rows + r] = sum * weight_scale + b_val;
                }
            }
        }
        GgmlType::Q4_0RocmFp4Fast => {
            let n_blocks = n_cols / 32;
            for r in 0..n_rows {
                let w_row = &weights_raw[r * row_bytes..(r + 1) * row_bytes];
                let b_val = bias.map(|b| b[r]).unwrap_or(0.0);
                for m in 0..m_tokens {
                    let a_row = &acts[m * n_cols..(m + 1) * n_cols];
                    let mut sum = 0.0f32;
                    for b in 0..n_blocks {
                        let blk = &w_row[b * 17..(b + 1) * 17];
                        let s = ue4m3_to_f32(blk[16]);
                        let a_blk = &a_row[b * 32..(b + 1) * 32];
                        let mut bsum = 0.0f32;
                        for j in 0..16 {
                            let byte = blk[j];
                            let w0 = KVALUES_ROCMFP4[(byte & 0x0F) as usize];
                            let w1 = KVALUES_ROCMFP4[(byte >> 4) as usize];
                            bsum = w0.mul_add(a_blk[j], bsum);
                            bsum = w1.mul_add(a_blk[j + 16], bsum);
                        }
                        sum = s.mul_add(bsum, sum);
                    }
                    out[m * n_rows + r] = sum * weight_scale + b_val;
                }
            }
        }
        _ => {
            let mut deq_row = vec![0.0f32; n_cols];
            for r in 0..n_rows {
                let w_row = &weights_raw[r * row_bytes..(r + 1) * row_bytes];
                dequantize_row_to_f32(w_row, dtype, n_cols, weight_scale, &mut deq_row);
                let b_val = bias.map(|b| b[r]).unwrap_or(0.0);
                for m in 0..m_tokens {
                    let a_row = &acts[m * n_cols..(m + 1) * n_cols];
                    let mut sum = 0.0f32;
                    for c in 0..n_cols {
                        sum = deq_row[c].mul_add(a_row[c], sum);
                    }
                    out[m * n_rows + r] = sum + b_val;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fp16_roundtrip() {
        for &v in &[0.0f32, 1.0, -1.0, 0.5, 3.14159, -42.5, 1e-3] {
            let h = f32_to_fp16(v);
            let r = fp16_to_f32(h);
            assert!((v - r).abs() <= v.abs() * 1e-2 + 1e-4, "v={} r={}", v, r);
        }
    }

    #[test]
    fn test_q8_0_gemm_accuracy() {
        let mut weights_f32 = vec![0.0f32; 64 * 4];
        for (i, w) in weights_f32.iter_mut().enumerate() {
            *w = ((i as f32) * 0.13).sin() * 2.5;
        }
        let w_q8 = quantize_f32_to_q8_0(&weights_f32);
        let acts = (0..128).map(|i| ((i as f32) * 0.07).cos()).collect::<Vec<f32>>();
        let mut out_q8 = vec![0.0f32; 2 * 4];
        let mut out_ref = vec![0.0f32; 2 * 4];

        gemm_quant_f32(&w_q8, GgmlType::Q8_0, 1.0, None, &acts, &mut out_q8, 64, 4, 2);
        let w_bytes: Vec<u8> = weights_f32.iter().flat_map(|f| f.to_le_bytes()).collect();
        gemm_quant_f32(&w_bytes, GgmlType::F32, 1.0, None, &acts, &mut out_ref, 64, 4, 2);

        for i in 0..8 {
            assert!((out_q8[i] - out_ref[i]).abs() < 0.15, "idx {}: q8={} ref={}", i, out_q8[i], out_ref[i]);
        }
    }

    #[test]
    fn test_rocmfp4_fast_gemm_accuracy() {
        let mut weights_f32 = vec![0.0f32; 32 * 2];
        for (i, w) in weights_f32.iter_mut().enumerate() {
            *w = KVALUES_ROCMFP4[i % 16] * 0.25;
        }
        let w_fp4 = quantize_f32_to_rocmfp4_fast(&weights_f32);
        let acts = vec![1.0f32; 32];
        let mut out_fp4 = vec![0.0f32; 2];
        let mut out_ref = vec![0.0f32; 2];

        gemm_quant_f32(&w_fp4, GgmlType::Q4_0RocmFp4Fast, 1.0, None, &acts, &mut out_fp4, 32, 2, 1);
        let w_bytes: Vec<u8> = weights_f32.iter().flat_map(|f| f.to_le_bytes()).collect();
        gemm_quant_f32(&w_bytes, GgmlType::F32, 1.0, None, &acts, &mut out_ref, 32, 2, 1);

        for i in 0..2 {
            assert!((out_fp4[i] - out_ref[i]).abs() < 1e-3, "idx {}: fp4={} ref={}", i, out_fp4[i], out_ref[i]);
        }
    }

    #[test]
    fn test_ue4m3_rocmfp4_scale_values() {
        assert_eq!(ue4m3_to_f32(0), 0.0);
        assert_eq!(ue4m3_to_f32(3), 3.0 * 2.0f32.powi(-10));
        assert_eq!(ue4m3_to_f32(8 + 5), 13.0 * 2.0f32.powi(-10));
        assert_eq!(ue4m3_to_f32((15 << 3) | 6), 14.0 * 16.0);
        assert_eq!(ue4m3_to_f32(0x7F), 0.0);
        assert_eq!(ue4m3_to_f32(0x80), 0.0);
    }

    #[test]
    fn test_ggml_type_metadata_all_variants() {
        let cases = [
            (0u32, GgmlType::F32, 1usize, 4usize),
            (1, GgmlType::F16, 1, 2),
            (2, GgmlType::Q4_0, 32, 18),
            (6, GgmlType::Q5_0, 32, 22),
            (7, GgmlType::Q5_1, 32, 24),
            (8, GgmlType::Q8_0, 32, 34),
            (9, GgmlType::Q8_1, 32, 36),
            (12, GgmlType::Q4_K, 256, 144),
            (13, GgmlType::Q5_K, 256, 176),
            (14, GgmlType::Q6_K, 256, 210),
            (20, GgmlType::IQ4_NL, 32, 18),
            (21, GgmlType::IQ3_S, 256, 110),
            (23, GgmlType::IQ4_XS, 256, 136),
            (30, GgmlType::BF16, 1, 2),
            (40, GgmlType::GgmlNvFp4, 64, 36),
            (100, GgmlType::Q4_0RocmFp4, 32, 18),
            (101, GgmlType::Q4_0RocmFp4Fast, 32, 17),
            (102, GgmlType::AbyssQ4G32, 32, 20),
            (103, GgmlType::AbyssQ5G32, 32, 24),
            (104, GgmlType::AbyssQ4_128Z6, 128, 72),
            (105, GgmlType::AbyssQ5_128Z6, 128, 88),
            (106, GgmlType::NvFp4, 128, 72),
            (107, GgmlType::MxFp8, 128, 132),
        ];
        for (id, ty, blck, bytes) in cases {
            assert_eq!(GgmlType::from_u32(id).unwrap(), ty);
            assert_eq!(ty as u32, id);
            assert_eq!(ty.block_elements(), blck);
            assert_eq!(ty.block_size(), blck);
            assert_eq!(ty.block_bytes(), bytes);
            assert_eq!(ty.type_size(), bytes);
            assert_eq!(ty.row_bytes(2560), (2560 / blck) * bytes);
        }
        assert!(GgmlType::from_u32(999).is_err());
    }

    #[test]
    fn test_get_scale_min_k4_all_subblocks() {
        let q: [u8; 12] = [
            0xC5, 0x8A, 0x4F, 0x33, // j=0..3 low 6 bits = scales, high 2 bits = upper bits of j=4..7 scales
            0x91, 0xE2, 0x64, 0xB7, // j=0..3 low 6 bits = mins, high 2 bits = upper bits of j=4..7 mins
            0x3A, 0x5B, 0x7C, 0x9D, // j=4..7 low nibble = scale low4, high nibble = min low4
        ];
        assert_eq!(get_scale_min_k4(0, &q), (0x05, 0x11));
        assert_eq!(get_scale_min_k4(1, &q), (0x0A, 0x22));
        assert_eq!(get_scale_min_k4(2, &q), (0x0F, 0x24));
        assert_eq!(get_scale_min_k4(3, &q), (0x33, 0x37));
        assert_eq!(get_scale_min_k4(4, &q), (0x3A, 0x23));
        assert_eq!(get_scale_min_k4(5, &q), (0x2B, 0x35));
        assert_eq!(get_scale_min_k4(6, &q), (0x1C, 0x17));
        assert_eq!(get_scale_min_k4(7, &q), (0x0D, 0x29));
    }

    #[test]
    fn test_k_iq_q5_q6_dequant_bit_exact_against_llama_cpp() {
        fn fill_det(len: usize, seed: u32) -> Vec<u8> {
            let mut s = seed;
            let mut buf = vec![0u8; len];
            for b in &mut buf {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                *b = (s >> 24) as u8;
            }
            buf
        }
        fn fnv1a_f32(vals: &[f32]) -> u64 {
            let mut h: u64 = 14695981039346656037;
            for &v in vals {
                h ^= v.to_bits() as u64;
                h = h.wrapping_mul(1099511628211);
            }
            h
        }

        let d1 = 0x3800u16.to_le_bytes(); // 0.5
        let d2 = 0x3400u16.to_le_bytes(); // 0.25
        let m1 = 0xB000u16.to_le_bytes(); // -0.125
        let m2 = 0x2C00u16.to_le_bytes(); // 0.0625

        // Q5_0 (2 blocks = 64 elems)
        let mut raw = fill_det(44, 1);
        raw[0..2].copy_from_slice(&d1);
        raw[22..24].copy_from_slice(&d2);
        let mut out = vec![0.0f32; 64];
        dequantize_row_to_f32(&raw, GgmlType::Q5_0, 64, 1.0, &mut out);
        assert_eq!(fnv1a_f32(&out), 0x6b2971713c5d0825);
        assert_eq!(out[0].to_bits(), 0x40400000);
        assert_eq!(out[17].to_bits(), 0xc0800000);
        assert_eq!(out[63].to_bits(), 0xc0300000);

        // Q5_1 (2 blocks = 64 elems)
        let mut raw = fill_det(48, 2);
        raw[0..2].copy_from_slice(&d1);
        raw[2..4].copy_from_slice(&m1);
        raw[24..26].copy_from_slice(&d2);
        raw[26..28].copy_from_slice(&m2);
        let mut out = vec![0.0f32; 64];
        dequantize_row_to_f32(&raw, GgmlType::Q5_1, 64, 1.0, &mut out);
        assert_eq!(fnv1a_f32(&out), 0xd17e9d520ead0825);
        assert_eq!(out[0].to_bits(), 0x412e0000);
        assert_eq!(out[17].to_bits(), 0x40ac0000);
        assert_eq!(out[63].to_bits(), 0x40640000);

        // Q4_K (2 blocks = 512 elems)
        let mut raw = fill_det(288, 3);
        raw[0..2].copy_from_slice(&d1);
        raw[2..4].copy_from_slice(&m2);
        raw[144..146].copy_from_slice(&d2);
        raw[146..148].copy_from_slice(&m1);
        let mut out = vec![0.0f32; 512];
        dequantize_row_to_f32(&raw, GgmlType::Q4_K, 512, 1.0, &mut out);
        assert_eq!(fnv1a_f32(&out), 0x3f0a37b907979b25);
        assert_eq!(out[0].to_bits(), 0x43298000);
        assert_eq!(out[199].to_bits(), 0x43035000);
        assert_eq!(out[511].to_bits(), 0x42fc4000);

        // Verify weight_scale scales Q4_K linearly
        let mut out_scaled = vec![0.0f32; 512];
        dequantize_row_to_f32(&raw, GgmlType::Q4_K, 512, 0.5, &mut out_scaled);
        for i in 0..512 {
            assert!((out_scaled[i] - out[i] * 0.5).abs() < 1e-5);
        }

        // Q5_K (2 blocks = 512 elems)
        let mut raw = fill_det(352, 4);
        raw[0..2].copy_from_slice(&d1);
        raw[2..4].copy_from_slice(&m2);
        raw[176..178].copy_from_slice(&d2);
        raw[178..180].copy_from_slice(&m1);
        let mut out = vec![0.0f32; 512];
        dequantize_row_to_f32(&raw, GgmlType::Q5_K, 512, 1.0, &mut out);
        assert_eq!(fnv1a_f32(&out), 0x5f6b76d7b4d85b25);
        assert_eq!(out[0].to_bits(), 0x428ec000);
        assert_eq!(out[199].to_bits(), 0x42248000);
        assert_eq!(out[511].to_bits(), 0x42a20000);

        // Q6_K (2 blocks = 512 elems)
        let mut raw = fill_det(420, 5);
        raw[208..210].copy_from_slice(&d1);
        raw[418..420].copy_from_slice(&d2);
        let mut out = vec![0.0f32; 512];
        dequantize_row_to_f32(&raw, GgmlType::Q6_K, 512, 1.0, &mut out);
        assert_eq!(fnv1a_f32(&out), 0x36789dfde56b5b25);
        assert_eq!(out[0].to_bits(), 0xc2f00000);
        assert_eq!(out[199].to_bits(), 0x43bd0000);
        assert_eq!(out[511].to_bits(), 0x43af8000);

        // IQ4_NL (2 blocks = 64 elems) + fast helper parity
        let mut raw = fill_det(36, 6);
        raw[0..2].copy_from_slice(&d1);
        raw[18..20].copy_from_slice(&d2);
        let mut out = vec![0.0f32; 64];
        dequantize_row_to_f32(&raw, GgmlType::IQ4_NL, 64, 1.0, &mut out);
        assert_eq!(fnv1a_f32(&out), 0xa1c3f4f15f970825);
        assert_eq!(out[0].to_bits(), 0x420a0000);
        assert_eq!(out[17].to_bits(), 0x42320000);
        assert_eq!(out[63].to_bits(), 0xc1a60000);
        let mut fast = vec![0.0f32; 64];
        dequantize_iq4_nl_row(&raw, &mut fast);
        for i in 0..64 {
            assert_eq!(fast[i].to_bits(), out[i].to_bits());
        }

        // IQ3_S (2 blocks = 512 elems)
        let mut raw = fill_det(220, 7);
        raw[0..2].copy_from_slice(&d1);
        raw[110..112].copy_from_slice(&d2);
        let mut out = vec![0.0f32; 512];
        dequantize_row_to_f32(&raw, GgmlType::IQ3_S, 512, 1.0, &mut out);
        assert_eq!(fnv1a_f32(&out), 0xc55617762c094b25);
        assert_eq!(out[0].to_bits(), 0xc20a0000);
        assert_eq!(out[199].to_bits(), 0xc0600000);
        assert_eq!(out[511].to_bits(), 0xc1ba0000);

        // IQ4_XS (2 blocks = 512 elems)
        let mut raw = fill_det(272, 8);
        raw[0..2].copy_from_slice(&d1);
        raw[136..138].copy_from_slice(&d2);
        let mut out = vec![0.0f32; 512];
        dequantize_row_to_f32(&raw, GgmlType::IQ4_XS, 512, 1.0, &mut out);
        assert_eq!(fnv1a_f32(&out), 0x3c5f4af977d78b25);
        assert_eq!(out[0].to_bits(), 0x444b2000);
        assert_eq!(out[199].to_bits(), 0xc3840000);
        assert_eq!(out[511].to_bits(), 0x43f4c000);
    }

    #[test]
    fn test_abyss_native_q4_q5_roundtrip_and_swizzle() {
        assert!(GgmlType::AbyssQ4G32.is_abyss_native());
        assert!(GgmlType::AbyssQ5G32.is_abyss_native());
        assert!(!GgmlType::Q4_K.is_abyss_native());

        // Deterministic synthetic weight row (256 elems = 8 blocks of 32), including
        // constant blocks, negative-only blocks, asymmetric ranges, and subnormals.
        let mut src = vec![0.0f32; 256];
        for i in 0..256 {
            src[i] = match i / 32 {
                0 => 0.0,                                      // all zeros
                1 => -1.25,                                    // constant non-zero
                2 => ((i as f32) - 80.0) * 0.037,              // linear negative/positive
                _ => ((i as f32) * 0.317).sin() * 1.7 + 0.25,  // asymmetric sine
            };
        }

        // ABYSS_Q4_G32
        let mut raw_q4 = vec![0u8; GgmlType::AbyssQ4G32.row_bytes(256)];
        quantize_row_from_f32(&src, GgmlType::AbyssQ4G32, &mut raw_q4).unwrap();
        let mut dec_q4 = vec![0.0f32; 256];
        dequantize_row_to_f32(&raw_q4, GgmlType::AbyssQ4G32, 256, 1.0, &mut dec_q4);

        // Verify constant blocks recover exactly and SQNR > 24 dB on non-constant blocks
        for i in 0..32 {
            assert_eq!(dec_q4[i], 0.0);
        }
        for i in 32..64 {
            assert!((dec_q4[i] - (-1.25)).abs() < 1e-4);
        }
        let mut sig_pow = 0.0f64;
        let mut err_pow_q4 = 0.0f64;
        for i in 64..256 {
            sig_pow += (src[i] as f64).powi(2);
            err_pow_q4 += ((src[i] - dec_q4[i]) as f64).powi(2);
        }
        let sqnr_q4 = 10.0 * (sig_pow / err_pow_q4).log10();
        assert!(sqnr_q4 > 24.0, "ABYSS_Q4_G32 SQNR too low: {:.2} dB", sqnr_q4);

        // ABYSS_Q5_G32
        let mut raw_q5 = vec![0u8; GgmlType::AbyssQ5G32.row_bytes(256)];
        quantize_row_from_f32(&src, GgmlType::AbyssQ5G32, &mut raw_q5).unwrap();
        let mut dec_q5 = vec![0.0f32; 256];
        dequantize_row_to_f32(&raw_q5, GgmlType::AbyssQ5G32, 256, 1.0, &mut dec_q5);

        let mut err_pow_q5 = 0.0f64;
        for i in 64..256 {
            err_pow_q5 += ((src[i] - dec_q5[i]) as f64).powi(2);
        }
        let sqnr_q5 = 10.0 * (sig_pow / err_pow_q5).log10();
        assert!(sqnr_q5 > 30.0, "ABYSS_Q5_G32 SQNR too low: {:.2} dB", sqnr_q5);
        assert!(sqnr_q5 > sqnr_q4 + 5.0, "Q5 ({:.2}) should beat Q4 ({:.2}) by >5 dB", sqnr_q5, sqnr_q4);

        // Verify the exact GPU sudot4 unpack formula on ABYSS_Q5_G32 block 3:
        let blk = &raw_q5[3 * 24..4 * 24];
        let d = fp16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let m = fp16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
        for j in 0..4usize {
            let qs = u32::from_le_bytes(blk[8 + j * 4..12 + j * 4].try_into().unwrap());
            let q_lo = (qs & 0x0F0F_0F0Fu32) | ((qh << (4 - j)) & 0x1010_1010u32);
            let q_hi = ((qs >> 4) & 0x0F0F_0F0Fu32) | ((qh >> j) & 0x1010_1010u32);
            for b in 0..4usize {
                let w0 = d * (((q_lo >> (8 * b)) & 0xFF) as f32) + m;
                let w1 = d * (((q_hi >> (8 * b)) & 0xFF) as f32) + m;
                assert_eq!(w0.to_bits(), dec_q5[3 * 32 + j * 4 + b].to_bits());
                assert_eq!(w1.to_bits(), dec_q5[3 * 32 + 16 + j * 4 + b].to_bits());
            }
        }

        // ABYSS_Q4_128Z6 (104) & ABYSS_Q5_128Z6 (105) roundtrip + SQNR check
        assert!(GgmlType::AbyssQ4_128Z6.is_abyss_native());
        assert!(GgmlType::AbyssQ5_128Z6.is_abyss_native());
        let mut raw_104 = vec![0u8; GgmlType::AbyssQ4_128Z6.row_bytes(256)];
        quantize_row_from_f32(&src, GgmlType::AbyssQ4_128Z6, &mut raw_104).unwrap();
        let mut dec_104 = vec![0.0f32; 256];
        dequantize_row_to_f32(&raw_104, GgmlType::AbyssQ4_128Z6, 256, 1.0, &mut dec_104);
        let mut err_104 = 0.0f64;
        for i in 64..256 {
            err_104 += ((src[i] - dec_104[i]) as f64).powi(2);
        }
        let sqnr_104 = 10.0 * (sig_pow / err_104).log10();
        assert!(sqnr_104 > 22.0, "ABYSS_Q4_128Z6 SQNR too low: {:.2} dB", sqnr_104);

        let mut raw_105 = vec![0u8; GgmlType::AbyssQ5_128Z6.row_bytes(256)];
        quantize_row_from_f32(&src, GgmlType::AbyssQ5_128Z6, &mut raw_105).unwrap();
        let mut dec_105 = vec![0.0f32; 256];
        dequantize_row_to_f32(&raw_105, GgmlType::AbyssQ5_128Z6, 256, 1.0, &mut dec_105);
        let mut err_105 = 0.0f64;
        for i in 64..256 {
            err_105 += ((src[i] - dec_105[i]) as f64).powi(2);
        }
        let sqnr_105 = 10.0 * (sig_pow / err_105).log10();
        assert!(sqnr_105 > 28.0, "ABYSS_Q5_128Z6 SQNR too low: {:.2} dB", sqnr_105);
        assert!(sqnr_105 > sqnr_104 + 5.0, "105 ({:.2}) should beat 104 ({:.2}) by >5 dB", sqnr_105, sqnr_104);
    }

    #[test]
    fn test_imatrix_weighted_quant_beats_unweighted_on_salient_channels() {
        // Construct a 128-element row with low-importance outliers at idx 0,32,64,96 and
        // high-importance small-amplitude channels elsewhere.
        let mut src = vec![0.0f32; 128];
        let mut imat = vec![100.0f32; 128];
        for i in 0..128 {
            if i % 32 == 0 {
                src[i] = 8.5; // rare outlier channel with tiny activation variance
                imat[i] = 0.01;
            } else {
                src[i] = ((i as f32) * 0.29).sin() * 0.65;
            }
        }
        for dtype in [
            GgmlType::AbyssQ4G32,
            GgmlType::AbyssQ5G32,
            GgmlType::AbyssQ4_128Z6,
            GgmlType::AbyssQ5_128Z6,
        ] {
            let mut raw_u = vec![0u8; dtype.row_bytes(128)];
            let mut raw_w = vec![0u8; dtype.row_bytes(128)];
            quantize_row_from_f32(&src, dtype, &mut raw_u).unwrap();
            quantize_row_from_f32_weighted(&src, Some(&imat), dtype, &mut raw_w).unwrap();
            let mut dec_u = vec![0.0f32; 128];
            let mut dec_w = vec![0.0f32; 128];
            dequantize_row_to_f32(&raw_u, dtype, 128, 1.0, &mut dec_u);
            dequantize_row_to_f32(&raw_w, dtype, 128, 1.0, &mut dec_w);
            let wmse = |dec: &[f32]| -> f64 {
                (0..128)
                    .map(|i| (imat[i] as f64) * ((src[i] - dec[i]) as f64).powi(2))
                    .sum()
            };
            let eu = wmse(&dec_u);
            let ew = wmse(&dec_w);
            assert!(
                ew < eu,
                "{}: weighted MSE ({:.4}) should beat unweighted ({:.4})",
                dtype.name(),
                ew,
                eu
            );
        }
    }

    #[test]
    fn test_nvfp4_and_mxfp8_bit_exact_dequant_and_pack() {
        assert_eq!(std::mem::size_of::<BlockNvFp4>(), 72);
        assert_eq!(std::mem::size_of::<BlockMxFp8>(), 132);
        assert!(GgmlType::NvFp4.is_inkling_native());
        assert!(GgmlType::MxFp8.is_inkling_native());
        assert!(!GgmlType::NvFp4.is_abyss_native());
        assert!(!GgmlType::MxFp8.is_abyss_native());

        // Verify OCP FP8 E4M3FN exact values across key edge cases.
        assert_eq!(fp8_e4m3fn_to_f32(0x00).to_bits(), 0.0f32.to_bits());
        assert_eq!(fp8_e4m3fn_to_f32(0x80).to_bits(), (-0.0f32).to_bits());
        assert_eq!(fp8_e4m3fn_to_f32(0x01), 2.0f32.powi(-9));
        assert_eq!(fp8_e4m3fn_to_f32(0x07), 7.0 * 2.0f32.powi(-9));
        assert_eq!(fp8_e4m3fn_to_f32(0x08), 8.0 * 2.0f32.powi(-9));
        assert_eq!(fp8_e4m3fn_to_f32(0x38), 1.0f32);
        assert_eq!(fp8_e4m3fn_to_f32(0xB8), -1.0f32);
        assert_eq!(fp8_e4m3fn_to_f32(0x7E), 448.0f32);
        assert_eq!(fp8_e4m3fn_to_f32(0xFE), -448.0f32);
        assert!(fp8_e4m3fn_to_f32(0x7F).is_nan());
        assert!(fp8_e4m3fn_to_f32(0xFF).is_nan());

        // Verify UE8M0 exact values including subnormal 0 -> 2^-127 and NaN at 255.
        assert_eq!(ue8m0_to_f32(0), 2.0f32.powi(-127));
        assert_eq!(ue8m0_to_f32(1), 2.0f32.powi(-126));
        assert_eq!(ue8m0_to_f32(127), 1.0f32);
        assert_eq!(ue8m0_to_f32(128), 2.0f32);
        assert_eq!(ue8m0_to_f32(254), 2.0f32.powi(127));
        assert!(ue8m0_to_f32(255).is_nan());

        // Bit-exact NVFP4 pack + dequant (K = 256 = 2 superblocks, 16 groups of 16)
        let k = 256usize;
        let mut nibbles = vec![0u8; k / 2];
        for j in 0..nibbles.len() {
            let lo = (j * 2) as u8 & 0x0F;
            let hi = (j * 2 + 1) as u8 & 0x0F;
            nibbles[j] = lo | (hi << 4);
        }
        let nv_scales: Vec<u8> = (0..16)
            .map(|g| match g {
                0 => 0x00,
                1 => 0x03, // subnormal 3 * 2^-9
                2 => 0x38, // 1.0
                3 => 0x40, // 2.0
                4 => 0x7E, // 448.0
                _ => ((g as u8 * 7 + 12) & 0x7E).min(0x7E),
            })
            .collect();
        let mut packed_nv = vec![0u8; GgmlType::NvFp4.row_bytes(k)];
        pack_nvfp4_row_verbatim(&nibbles, &nv_scales, &mut packed_nv);

        let outer_scale = 1.75f32 / 2688.0f32;
        let mut dec_nv = vec![0.0f32; k];
        dequantize_row_to_f32(&packed_nv, GgmlType::NvFp4, k, outer_scale, &mut dec_nv);

        for i in 0..k {
            let byte = nibbles[i / 2];
            let nib = if i % 2 == 0 { byte & 0x0F } else { byte >> 4 };
            let bs = fp8_e4m3fn_to_f32(nv_scales[i / 16]);
            let expected = (KVALUES_NVFP4_E2M1[nib as usize] * bs) * outer_scale;
            assert_eq!(
                dec_nv[i].to_bits(),
                expected.to_bits(),
                "NVFP4 mismatch at elem {}",
                i
            );
        }

        // Verify GEMM with NVFP4 matches F32 reference
        let acts: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.13).sin()).collect();
        let mut out_nv = [0.0f32; 1];
        gemm_quant_f32(
            &packed_nv,
            GgmlType::NvFp4,
            outer_scale,
            None,
            &acts,
            &mut out_nv,
            k,
            1,
            1,
        );
        let ref_dot: f32 = dec_nv.iter().zip(acts.iter()).map(|(w, a)| w * a).sum();
        assert!(
            (out_nv[0] - ref_dot).abs() < 1e-5,
            "NVFP4 gemm {} vs {}",
            out_nv[0],
            ref_dot
        );

        // Bit-exact MXFP8 pack + dequant (K = 256 = 2 superblocks, 8 groups of 32)
        let mut fp8_bytes = vec![0u8; k];
        for i in 0..k {
            let mut c = (i as u8).wrapping_mul(37).wrapping_add(11);
            if (c & 0x7F) == 0x7F {
                c ^= 1;
            }
            fp8_bytes[i] = c;
        }
        let mx_scales: Vec<u8> = vec![0, 1, 120, 126, 127, 128, 133, 140];
        let mut packed_mx = vec![0u8; GgmlType::MxFp8.row_bytes(k)];
        pack_mxfp8_row_verbatim(&fp8_bytes, &mx_scales, &mut packed_mx);

        let mut dec_mx = vec![0.0f32; k];
        dequantize_row_to_f32(&packed_mx, GgmlType::MxFp8, k, 1.0, &mut dec_mx);
        for i in 0..k {
            let expected = fp8_e4m3fn_to_f32(fp8_bytes[i]) * ue8m0_to_f32(mx_scales[i / 32]);
            assert_eq!(
                dec_mx[i].to_bits(),
                expected.to_bits(),
                "MXFP8 mismatch at elem {}",
                i
            );
        }

        let mut out_mx = [0.0f32; 1];
        gemm_quant_f32(&packed_mx, GgmlType::MxFp8, 1.0, None, &acts, &mut out_mx, k, 1, 1);
        let ref_mx: f32 = dec_mx.iter().zip(acts.iter()).map(|(w, a)| w * a).sum();
        assert!(
            (out_mx[0] - ref_mx).abs() < 1e-4,
            "MXFP8 gemm {} vs {}",
            out_mx[0],
            ref_mx
        );

        // Bit-exact GGML_TYPE_NVFP4 (40) dequant (K = 64 = 1 block = 4 sub-blocks of 16, split-half!)
        let mut ggml_nv = [0u8; 36];
        ggml_nv[0..4].copy_from_slice(&[0x38, 0x40, 0x03, 0x00]); // 1.0*0.5, 2.0*0.5, subnorm*0.5, 0.0
        for i in 0..32 {
            ggml_nv[4 + i] = ((i as u8) & 0x0F) | ((((i + 3) as u8) & 0x0F) << 4);
        }
        let mut dec_ggml = [0.0f32; 64];
        dequantize_row_to_f32(&ggml_nv, GgmlType::GgmlNvFp4, 64, 0.25, &mut dec_ggml);
        for s in 0..4 {
            let d = ggml_ue4m3_to_f32(ggml_nv[s]) * 0.25;
            for j in 0..8 {
                let byte = ggml_nv[4 + s * 8 + j];
                let e0 = (KVALUES_MXFP4[(byte & 0x0F) as usize] as f32) * d;
                let e1 = (KVALUES_MXFP4[(byte >> 4) as usize] as f32) * d;
                assert_eq!(dec_ggml[s * 16 + j].to_bits(), e0.to_bits());
                assert_eq!(dec_ggml[s * 16 + j + 8].to_bits(), e1.to_bits());
            }
        }
    }
}
