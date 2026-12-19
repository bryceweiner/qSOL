//! Lightweight Anchor / Codama JSON IDL Borsh instruction decoder.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

fn anchor_discriminator(ix_name: &str) -> [u8; 8] {
    let mut hasher = Sha256::new();
    hasher.update(format!("global:{ix_name}").as_bytes());
    let digest = hasher.finalize();
    let mut disc = [0u8; 8];
    disc.copy_from_slice(&digest[..8]);
    disc
}

fn decode_type(ty: &Value, data: &[u8], off: &mut usize) -> Result<Value, String> {
    if let Some(prim) = ty.as_str() {
        return match prim {
            "bool" => {
                if *off + 1 > data.len() { return Err("truncated bool".into()); }
                let v = data[*off] != 0;
                *off += 1;
                Ok(json!(v))
            }
            "u8" => {
                if *off + 1 > data.len() { return Err("truncated u8".into()); }
                let v = data[*off]; *off += 1; Ok(json!(v))
            }
            "u16" => {
                if *off + 2 > data.len() { return Err("truncated u16".into()); }
                let v = u16::from_le_bytes(data[*off..*off+2].try_into().unwrap()); *off += 2; Ok(json!(v))
            }
            "u32" => {
                if *off + 4 > data.len() { return Err("truncated u32".into()); }
                let v = u32::from_le_bytes(data[*off..*off+4].try_into().unwrap()); *off += 4; Ok(json!(v))
            }
            "u64" => {
                if *off + 8 > data.len() { return Err("truncated u64".into()); }
                let v = u64::from_le_bytes(data[*off..*off+8].try_into().unwrap()); *off += 8; Ok(json!(v))
            }
            "u128" => {
                if *off + 16 > data.len() { return Err("truncated u128".into()); }
                let v = u128::from_le_bytes(data[*off..*off+16].try_into().unwrap()); *off += 16; Ok(json!(v.to_string()))
            }
            "i64" => {
                if *off + 8 > data.len() { return Err("truncated i64".into()); }
                let v = i64::from_le_bytes(data[*off..*off+8].try_into().unwrap()); *off += 8; Ok(json!(v))
            }
            "pubkey" | "publicKey" => {
                if *off + 32 > data.len() { return Err("truncated pubkey".into()); }
                let s = bs58::encode(&data[*off..*off+32]).into_string();
                *off += 32;
                Ok(json!(s))
            }
            "string" => {
                if *off + 4 > data.len() { return Err("truncated string len".into()); }
                let len = u32::from_le_bytes(data[*off..*off+4].try_into().unwrap()) as usize;
                *off += 4;
                if *off + len > data.len() { return Err("truncated string body".into()); }
                let s = String::from_utf8_lossy(&data[*off..*off+len]).to_string();
                *off += len;
                Ok(json!(s))
            }
            "bytes" => {
                if *off + 4 > data.len() { return Err("truncated bytes len".into()); }
                let len = u32::from_le_bytes(data[*off..*off+4].try_into().unwrap()) as usize;
                *off += 4;
                if *off + len > data.len() { return Err("truncated bytes body".into()); }
                let b = hex_encode(&data[*off..*off+len]);
                *off += len;
                Ok(json!(b))
            }
            other => Err(format!("unsupported IDL primitive: {other}")),
        };
    }
    if let Some(obj) = ty.as_object() {
        if let Some(inner) = obj.get("option") {
            if *off + 1 > data.len() { return Err("truncated option tag".into()); }
            let tag = data[*off]; *off += 1;
            return if tag == 0 { Ok(Value::Null) } else { decode_type(inner, data, off) };
        }
        if let Some(inner) = obj.get("vec") {
            if *off + 4 > data.len() { return Err("truncated vec len".into()); }
            let len = u32::from_le_bytes(data[*off..*off+4].try_into().unwrap()) as usize;
            *off += 4;
            let mut items = Vec::with_capacity(len.min(4096));
            for _ in 0..len { items.push(decode_type(inner, data, off)?); }
            return Ok(Value::Array(items));
        }
    }
    Err(format!("unsupported IDL type node: {ty}"))
}

fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn decode_ix_json(idl_str: &str, ix_data: &[u8]) -> Result<String, String> {
    let idl: Value = serde_json::from_str(idl_str).map_err(|e| format!("invalid IDL JSON: {e}"))?;
    let ixs = idl
        .get("instructions")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "IDL missing instructions array".to_string())?;

    if ix_data.len() < 8 {
        return Ok(json!({
            "name": "unknown",
            "raw_hex": hex_encode(ix_data),
        }).to_string());
    }

    let disc = &ix_data[..8];
    for ix in ixs {
        let name = ix.get("name").and_then(|v| v.as_str()).unwrap_or("");
        if name.is_empty() { continue; }
        let matches = if let Some(arr) = ix.get("discriminator").and_then(|v| v.as_array()) {
            arr.len() == 8 && arr.iter().enumerate().all(|(i, x)| x.as_u64() == Some(disc[i] as u64))
        } else {
            anchor_discriminator(name) == disc
        };
        if !matches { continue; }

        let mut off = 8usize;
        let mut args_obj = serde_json::Map::new();
        if let Some(args) = ix.get("args").and_then(|v| v.as_array()) {
            for arg in args {
                let aname = arg.get("name").and_then(|v| v.as_str()).unwrap_or("arg");
                let ty = arg.get("type").ok_or_else(|| format!("arg {aname} missing type"))?;
                let val = decode_type(ty, ix_data, &mut off)?;
                args_obj.insert(aname.to_string(), val);
            }
        }
        return Ok(json!({
            "name": name,
            "discriminator_hex": hex_encode(disc),
            "args": args_obj,
        }).to_string());
    }

    Ok(json!({
        "name": "unknown",
        "discriminator_hex": hex_encode(disc),
        "raw_hex": hex_encode(ix_data),
    }).to_string())
}
