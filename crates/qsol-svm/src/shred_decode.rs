//! Real Agave 4.5.1 Merkle shred parser, Reed-Solomon FEC recovery,
//! and Alpenglow BlockComponent / BlockFooterV1 decoder (zero RocksDB!).

use agave_shred_wire_format::{
    constants::{
        CODE_SHREDS, DATA_SHREDS, MERKLE_PROOF_ENTRIES, OFFSET_OF_DATA_SIZE, OFFSET_OF_FLAGS,
        OFFSET_OF_NUM_CODE_SHREDS, OFFSET_OF_NUM_DATA_SHREDS, OFFSET_OF_PARENT_OFFSET,
        OFFSET_OF_POSITION, SIZE_OF_MERKLE_PROOF_ENTRY, sections_with_proof_entries,
    },
    headers::{CommonHeader, peek_variant_byte},
    kind::{Code, Data},
    shred_variant::ShredVariant,
};
use base64::Engine as _;
use reed_solomon_erasure::galois_8::ReedSolomon;
use serde::Deserialize;
use serde_json::json;
use solana_entry::{
    block_component::{
        BlockMarkerV1, ParsedBlockComponent, VersionedBlockFooter, VersionedBlockMarker,
    },
    block_component_parser,
};
use wincode::SchemaRead;

const DATA_COMPLETE_FLAG: u8 = 0b0100_0000;
const LAST_IN_SLOT_FLAG: u8 = 0b1000_0000;

fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn parse_shred_json(bytes: &[u8]) -> Result<String, String> {
    let variant_byte = peek_variant_byte(bytes).map_err(|e| format!("shred variant err: {e}"))?;
    let variant = match variant_byte {
        0x66 => ShredVariant::MerkleCode,
        0x76 => ShredVariant::MerkleCodeResigned,
        0x96 => ShredVariant::MerkleData,
        0xb6 => ShredVariant::MerkleDataResigned,
        other => return Err(format!("unsupported/invalid shred variant byte: 0x{other:02x}")),
    };
    let is_data = matches!(variant, ShredVariant::MerkleData | ShredVariant::MerkleDataResigned);
    let resigned = matches!(
        variant,
        ShredVariant::MerkleDataResigned | ShredVariant::MerkleCodeResigned
    );

    let sections = if is_data {
        sections_with_proof_entries::<Data>(MERKLE_PROOF_ENTRIES, resigned)
    } else {
        sections_with_proof_entries::<Code>(MERKLE_PROOF_ENTRIES, resigned)
    }
    .ok_or_else(|| "invalid shred section layout".to_string())?;

    let min_len = sections
        .retransmitter_signature
        .map(|s| s.end)
        .unwrap_or(sections.merkle_proof.end);
    if bytes.len() < min_len {
        return Err(format!("shred too short: {} < {}", bytes.len(), min_len));
    }

    let mut hdr_slice = &bytes[sections.signature.end..];
    let common = <CommonHeader as SchemaRead<wincode::config::DefaultConfig>>::get(&mut hdr_slice)
        .map_err(|e| format!("common header parse failed: {e}"))?;

    let proof_bytes = &bytes[sections.merkle_proof.as_range()];
    let proof_hex: Vec<String> = proof_bytes
        .chunks_exact(SIZE_OF_MERKLE_PROOF_ENTRY)
        .map(hex_encode)
        .collect();

    let b64 = base64::engine::general_purpose::STANDARD;
    let sig_hex = hex_encode(&bytes[sections.signature.as_range()]);
    let chained_hex = hex_encode(&bytes[sections.chained_merkle_root.as_range()]);
    let erasure_shard_b64 = b64.encode(&bytes[sections.erasure_shard.as_range()]);
    let merkle_leaf_b64 = b64.encode(&bytes[sections.merkle_leaf.as_range()]);

    if is_data {
        let parent_offset = u16::from_le_bytes([
            bytes[OFFSET_OF_PARENT_OFFSET],
            bytes[OFFSET_OF_PARENT_OFFSET + 1],
        ]);
        let flags = bytes[OFFSET_OF_FLAGS];
        let size = u16::from_le_bytes([bytes[OFFSET_OF_DATA_SIZE], bytes[OFFSET_OF_DATA_SIZE + 1]]);
        let data_end = (size as usize).min(sections.body.end);
        let payload = if data_end >= sections.body.start {
            &bytes[sections.body.start..data_end]
        } else {
            &[]
        };
        Ok(json!({
            "kind": "data",
            "resigned": resigned,
            "slot": common.slot,
            "index": common.index,
            "version": common.version,
            "fec_set_index": common.fec_set_index,
            "parent_offset": parent_offset,
            "flags": flags,
            "data_complete": (flags & DATA_COMPLETE_FLAG) != 0,
            "last_in_slot": (flags & LAST_IN_SLOT_FLAG) != 0,
            "declared_size": size,
            "num_data_shreds": DATA_SHREDS,
            "num_coding_shreds": CODE_SHREDS,
            "signature_hex": sig_hex,
            "chained_merkle_root_hex": chained_hex,
            "merkle_proof_hex": proof_hex,
            "merkle_leaf_b64": merkle_leaf_b64,
            "erasure_shard_b64": erasure_shard_b64,
            "body_b64": b64.encode(payload),
        })
        .to_string())
    } else {
        let num_data = u16::from_le_bytes([
            bytes[OFFSET_OF_NUM_DATA_SHREDS],
            bytes[OFFSET_OF_NUM_DATA_SHREDS + 1],
        ]);
        let num_coding = u16::from_le_bytes([
            bytes[OFFSET_OF_NUM_CODE_SHREDS],
            bytes[OFFSET_OF_NUM_CODE_SHREDS + 1],
        ]);
        let position = u16::from_le_bytes([
            bytes[OFFSET_OF_POSITION],
            bytes[OFFSET_OF_POSITION + 1],
        ]);
        Ok(json!({
            "kind": "code",
            "resigned": resigned,
            "slot": common.slot,
            "index": common.index,
            "version": common.version,
            "fec_set_index": common.fec_set_index,
            "num_data_shreds": num_data,
            "num_coding_shreds": num_coding,
            "position": position,
            "signature_hex": sig_hex,
            "chained_merkle_root_hex": chained_hex,
            "merkle_proof_hex": proof_hex,
            "merkle_leaf_b64": merkle_leaf_b64,
            "erasure_shard_b64": erasure_shard_b64,
        })
        .to_string())
    }
}

#[derive(Deserialize)]
struct FecRecoverInput {
    num_data: usize,
    num_coding: usize,
    shards_b64: Vec<Option<String>>,
}

pub fn fec_recover_json(req_json: &str) -> Result<String, String> {
    let req: FecRecoverInput =
        serde_json::from_str(req_json).map_err(|e| format!("invalid fec input json: {e}"))?;
    if req.num_data == 0 || req.num_coding == 0 || req.shards_b64.len() != req.num_data + req.num_coding {
        return Err("invalid FEC shard counts".into());
    }
    let b64 = base64::engine::general_purpose::STANDARD;
    let mut shards: Vec<Option<Vec<u8>>> = Vec::with_capacity(req.shards_b64.len());
    for s in req.shards_b64 {
        match s {
            Some(enc) => shards.push(Some(
                b64.decode(enc)
                    .map_err(|e| format!("bad shard base64: {e}"))?,
            )),
            None => shards.push(None),
        }
    }
    let rs = ReedSolomon::new(req.num_data, req.num_coding)
        .map_err(|e| format!("ReedSolomon init failed: {e}"))?;
    rs.reconstruct(&mut shards)
        .map_err(|e| format!("ReedSolomon reconstruct failed: {e}"))?;

    let recovered_data: Vec<String> = shards
        .into_iter()
        .take(req.num_data)
        .map(|o| b64.encode(o.unwrap_or_default()))
        .collect();
    Ok(json!({ "data_shards_b64": recovered_data }).to_string())
}

pub fn decode_block_component_json(bytes: &[u8]) -> Result<String, String> {
    let parsed = block_component_parser::parse(bytes.to_vec())
        .map_err(|e| format!("block component parse failed: {e}"))?;
    let b64 = base64::engine::general_purpose::STANDARD;

    match parsed {
        ParsedBlockComponent::EntryBatch(entries) => {
            let last_hash = entries.last().map(|e| e.hash.to_string()).unwrap_or_default();
            let mut raw_txs = Vec::new();
            for ev in entries {
                for tx in ev.transactions {
                    raw_txs.push(b64.encode(tx.data()));
                }
            }
            Ok(json!({
                "kind": "entry_batch",
                "last_hash": last_hash,
                "tx_count": raw_txs.len(),
                "raw_txs_b64": raw_txs,
            })
            .to_string())
        }
        ParsedBlockComponent::BlockMarker(marker) => match marker {
            VersionedBlockMarker::V1(BlockMarkerV1::BlockFooter(footer_prefixed)) => {
                let VersionedBlockFooter::V1(f) = footer_prefixed.inner();
                let decode_bm = |bm: &[u8]| -> String {
                    // solana-signer-store Base2: [0x00, num_bits_u16_le, raw_lsb0_bytes...]
                    if bm.len() >= 3 && bm[0] == 0 {
                        hex_encode(&bm[3..])
                    } else {
                        hex_encode(bm)
                    }
                };
                let cert_json = f.block_final_cert.as_ref().map(|c| {
                    let (fsig, fbm) = c.final_aggregate.as_parts();
                    let notar = c.notar_aggregate.as_ref().map(|n| {
                        let (nsig, nbm) = n.as_parts();
                        json!({
                            "sig_hex": hex_encode(&nsig.0),
                            "bitmap_hex": decode_bm(nbm),
                            "bitmap_raw_hex": hex_encode(nbm),
                        })
                    });
                    json!({
                        "slot": c.slot,
                        "block_id_hex": hex_encode(c.block_id.as_bytes()),
                        "final_sig_hex": hex_encode(&fsig.0),
                        "final_bitmap_hex": decode_bm(fbm),
                        "final_bitmap_raw_hex": hex_encode(fbm),
                        "notar_aggregate": notar,
                    })
                });
                Ok(json!({
                    "kind": "block_footer_v1",
                    "bank_hash": f.bank_hash.to_string(),
                    "block_producer_time_nanos": f.block_producer_time_nanos,
                    "user_agent": String::from_utf8_lossy(&f.block_user_agent).to_string(),
                    "block_final_cert": cert_json,
                })
                .to_string())
            }
            VersionedBlockMarker::V1(BlockMarkerV1::BlockHeader(h)) => {
                let inner = match h.inner() {
                    solana_entry::block_component::VersionedBlockHeader::V1(v) => v,
                };
                Ok(json!({
                    "kind": "block_header_v1",
                    "parent_slot": inner.parent_slot,
                    "parent_block_id_hex": hex_encode(inner.parent_block_id.as_bytes()),
                })
                .to_string())
            }
            VersionedBlockMarker::V1(BlockMarkerV1::UpdateParent(u)) => {
                let inner = match u.inner() {
                    solana_entry::block_component::VersionedUpdateParent::V1(v) => v,
                };
                Ok(json!({
                    "kind": "update_parent_v1",
                    "new_parent_slot": inner.new_parent_slot,
                    "new_parent_block_id_hex": hex_encode(inner.new_parent_block_id.as_bytes()),
                })
                .to_string())
            }
            VersionedBlockMarker::V1(BlockMarkerV1::GenesisCertificate(g)) => Ok(json!({
                "kind": "genesis_cert_v1",
                "slot": g.inner().slot,
                "block_id_hex": hex_encode(g.inner().block_id.as_bytes()),
            })
            .to_string()),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agave_shred_wire_format::constants::SIZE_OF_DATA_PAYLOAD;
    use serde_json::Value;
    use solana_entry::block_component::BlockFooterV1;
    use solana_hash::Hash;

    #[test]
    fn parses_real_merkle_data_shred_and_recovers_fec_and_footer() {
        // 1. Construct a valid 1203-byte MerkleData shred matching Agave 4.5.1 layout.
        let mut shred = vec![0u8; SIZE_OF_DATA_PAYLOAD];
        shred[64] = 0x96; // ShredVariant::MerkleData
        shred[65..73].copy_from_slice(&460_000_123u64.to_le_bytes()); // slot
        shred[73..77].copy_from_slice(&3u32.to_le_bytes()); // index
        shred[77..79].copy_from_slice(&50092u16.to_le_bytes()); // version
        shred[79..83].copy_from_slice(&0u32.to_le_bytes()); // fec_set_index
        shred[83..85].copy_from_slice(&1u16.to_le_bytes()); // parent_offset
        shred[85] = DATA_COMPLETE_FLAG | LAST_IN_SLOT_FLAG; // flags
        shred[86..88].copy_from_slice(&100u16.to_le_bytes()); // size
        shred[88..100].copy_from_slice(b"hello-alpeng");

        let parsed: Value = serde_json::from_str(&parse_shred_json(&shred).unwrap()).unwrap();
        assert_eq!(parsed["kind"], "data");
        assert_eq!(parsed["slot"], 460_000_123u64);
        assert_eq!(parsed["index"], 3);
        assert_eq!(parsed["data_complete"], true);
        assert_eq!(parsed["last_in_slot"], true);
        assert_eq!(parsed["merkle_proof_hex"].as_array().unwrap().len(), 6);

        // 2. Test Reed-Solomon 4+4 erasure recovery with 2 missing data shards.
        let b64 = base64::engine::general_purpose::STANDARD;
        let rs = ReedSolomon::new(4, 4).unwrap();
        let mut shards: Vec<Vec<u8>> = (0..4)
            .map(|i| vec![(i + 1) as u8; 32])
            .chain((0..4).map(|_| vec![0u8; 32]))
            .collect();
        rs.encode(&mut shards).unwrap();
        let orig0 = shards[0].clone();
        let orig2 = shards[2].clone();
        let mut req_shards: Vec<Option<String>> = shards.iter().map(|s| Some(b64.encode(s))).collect();
        req_shards[0] = None;
        req_shards[2] = None;
        let rec_req = json!({"num_data": 4, "num_coding": 4, "shards_b64": req_shards}).to_string();
        let rec_out: Value = serde_json::from_str(&fec_recover_json(&rec_req).unwrap()).unwrap();
        assert_eq!(b64.decode(rec_out["data_shards_b64"][0].as_str().unwrap()).unwrap(), orig0);
        assert_eq!(b64.decode(rec_out["data_shards_b64"][2].as_str().unwrap()).unwrap(), orig2);

        // 3. Test real Alpenglow BlockFooterV1 wire decode via solana-entry 4.5.1.
        let footer = BlockFooterV1 {
            bank_hash: Hash::new_unique(),
            block_producer_time_nanos: 1_766_000_000_000_000_000,
            block_user_agent: b"agave-4.5.1".to_vec(),
            block_final_cert: None,
            skip_reward_cert: None,
            notar_reward_cert: None,
        };
        let marker = VersionedBlockMarker::from_block_footer(footer.clone());
        let mut wire = 0u64.to_le_bytes().to_vec();
        wire.extend(wincode::serialize(&marker).unwrap());
        let dec: Value = serde_json::from_str(&decode_block_component_json(&wire).unwrap()).unwrap();
        assert_eq!(dec["kind"], "block_footer_v1");
        assert_eq!(dec["bank_hash"], footer.bank_hash.to_string());
        assert_eq!(dec["user_agent"], "agave-4.5.1");
    }
}
