//! PoB2 share-code encoding and decoding.
//!
//! Path of Building share codes are zlib-compressed XML documents encoded with
//! URL-safe base64 (usually without padding).  Archived and hand-edited codes
//! are often standard base64, sometimes wrapped or padded, so decoding accepts
//! all of those variants.

use std::io::{Read, Write};

use anyhow::{Context, Result, anyhow};
use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD, STANDARD_NO_PAD, URL_SAFE, URL_SAFE_NO_PAD};
use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;

/// Encode an XML document as a PoB2 share code.
pub fn encode_share_code(xml: &str) -> Result<String> {
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder
        .write_all(xml.as_bytes())
        .context("failed to compress build XML")?;
    let compressed = encoder
        .finish()
        .context("failed to finish compressing build XML")?;
    Ok(URL_SAFE_NO_PAD.encode(compressed))
}

/// Decode a PoB2 share code back into its XML document.
///
/// Whitespace inside the code is ignored.  URL-safe and standard alphabets are
/// both accepted, with or without padding.
pub fn decode_share_code(code: &str) -> Result<String> {
    let compact: String = code.chars().filter(|ch| !ch.is_whitespace()).collect();
    if compact.is_empty() {
        return Err(anyhow!("share code is empty"));
    }

    let engines = [&URL_SAFE_NO_PAD, &URL_SAFE, &STANDARD_NO_PAD, &STANDARD];
    let mut last_error = None;
    for engine in engines {
        match engine.decode(compact.as_bytes()) {
            Ok(compressed) => {
                let mut decoder = ZlibDecoder::new(compressed.as_slice());
                let mut xml = String::new();
                decoder
                    .read_to_string(&mut xml)
                    .context("share code payload is not valid zlib-compressed UTF-8")?;
                return Ok(xml);
            }
            Err(error) => last_error = Some(error),
        }
    }

    Err(anyhow!(
        "share code is not valid base64: {}",
        last_error
            .map(|error| error.to_string())
            .unwrap_or_else(|| "unknown error".to_string())
    ))
}

#[cfg(test)]
mod tests {
    use super::{decode_share_code, encode_share_code};

    fn sample_xml() -> String {
        r#"<?xml version="1.0" encoding="UTF-8"?>
<PathOfBuilding2>
  <Build targetVersion="0_1" level="82" className="Monk" ascendClassName="Invoker"/>
  <Tree activeSpec="1">
    <Spec treeVersion="0_5" classId="10" ascendClassId="2" nodes="1,2,3"/>
  </Tree>
</PathOfBuilding2>"#
            .to_string()
    }

    #[test]
    fn round_trip_preserves_xml() {
        let xml = sample_xml();
        let code = encode_share_code(&xml).expect("encode");
        let decoded = decode_share_code(&code).expect("decode");
        assert_eq!(decoded, xml);
    }

    #[test]
    fn round_trip_preserves_unicode() {
        let xml = "<PathOfBuilding2><Notes>Chakula cha mchana — 日本語</Notes></PathOfBuilding2>";
        let code = encode_share_code(xml).expect("encode");
        assert_eq!(decode_share_code(&code).expect("decode"), xml);
    }

    #[test]
    fn decode_accepts_surrounding_whitespace() {
        let xml = sample_xml();
        let code = encode_share_code(&xml).expect("encode");
        let padded = format!("  {code}\n");
        assert_eq!(decode_share_code(&padded).expect("decode"), xml);
    }

    #[test]
    fn decode_accepts_standard_base64() {
        use base64::Engine as _;
        use base64::engine::general_purpose::STANDARD;
        use flate2::Compression;
        use flate2::write::ZlibEncoder;
        use std::io::Write;

        let xml = sample_xml();
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(xml.as_bytes()).expect("write");
        let compressed = encoder.finish().expect("finish");
        let code = STANDARD.encode(compressed);
        assert_eq!(decode_share_code(&code).expect("decode"), xml);
    }

    #[test]
    fn decode_rejects_garbage() {
        assert!(decode_share_code("not a share code!").is_err());
        assert!(decode_share_code("").is_err());
    }
}
