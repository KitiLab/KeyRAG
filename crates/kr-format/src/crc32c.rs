//! Pure safe Rust table-driven CRC-32C (Castagnoli, reflected 0x82F63B78).

#[allow(clippy::indexing_slicing)] // const fn table init with bounded i < 256
const fn build_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut j = 0;
        while j < 8 {
            c = if (c & 1) != 0 {
                (c >> 1) ^ 0x82F6_3B78
            } else {
                c >> 1
            };
            j += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

static CRC32C_TABLE: [u32; 256] = build_table();

pub fn crc32c(init_crc: u32, data: &[u8]) -> u32 {
    let mut crc = !init_crc;
    for &b in data {
        let idx = ((crc ^ u32::from(b)) & 0xFF) as usize;
        if let Some(&entry) = CRC32C_TABLE.get(idx) {
            crc = entry ^ (crc >> 8);
        }
    }
    !crc
}
