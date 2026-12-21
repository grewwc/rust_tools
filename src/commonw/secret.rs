//! Lightweight secret encryption/decryption module
//!
//! Used to protect sensitive information such as the api_key in the model registry.
//!
//! # Design
//! - Secret file: `~/.configW.secret` (32 random bytes, base64-encoded, chmod 0600)
//! - Encrypted format: `enc:<base64(nonce_8bytes + ciphertext)>`
//! - Algorithm: XOR stream cipher; the keystream is SHA-256(secret + nonce + counter_le32) blocks
//!
//! # Security model
//! - Relies on file permissions (0600) to protect the secret
//! - A random nonce per encryption means the same plaintext yields different ciphertext
//! - Suitable for "data-at-rest protection", not an adversarial cryptographic scheme

use std::fs;
use std::io;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;

use base64::{Engine as _, engine::general_purpose::STANDARD as B64};
use rand::Rng;
use sha2::{Digest, Sha256};

use super::configw::config_path;

/// Secret file path: `~/.configW.secret`
///
/// Stored alongside the configuration file `~/.configW`, hidden by a leading `.` in the filename.
fn secret_path() -> PathBuf {
    let config = config_path();
    let parent = config.parent().unwrap_or(config.as_ref());
    parent.join(".configW.secret")
}

/// Reads or generates the secret (32 bytes)
fn load_or_create_secret() -> io::Result<Vec<u8>> {
    let path = secret_path();

    // Try to read the existing secret
    if path.exists() {
        let content = fs::read_to_string(&path)?;
        let trimmed = content.trim();
        if let Ok(key) = B64.decode(trimmed) {
            if key.len() == 32 {
                return Ok(key);
            }
        }
        // The file exists but has the wrong format: report an error
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "secret file {} has invalid format (expected 32-byte base64)",
                path.display()
            ),
        ));
    }

    // Generate a new secret
    let mut key = vec![0u8; 32];
    rand::rng().fill_bytes(&mut key);
    let encoded = B64.encode(&key);

    // Ensure the parent directory exists (usually the home directory, sibling of ~/.configW)
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }

    // Write the file and set permissions to 0600
    fs::write(&path, &encoded)?;
    let mut perms = fs::metadata(&path)?.permissions();
    perms.set_mode(0o600);
    fs::set_permissions(&path, perms)?;

    eprintln!("[secret] generated new key at {}", path.display());
    Ok(key)
}

/// Derives the keystream as SHA-256(secret + nonce + counter_le32) blocks
fn derive_keystream(secret: &[u8], nonce: &[u8], len: usize) -> Vec<u8> {
    let mut stream = Vec::with_capacity(len);
    let mut counter = 0u32;

    while stream.len() < len {
        let mut hasher = Sha256::new();
        hasher.update(secret);
        hasher.update(nonce);
        hasher.update(counter.to_le_bytes());
        let hash = hasher.finalize();
        stream.extend_from_slice(&hash);
        counter += 1;
    }

    stream.truncate(len);
    stream
}

/// Encrypts plaintext and returns an `enc:<base64>` string
pub fn encrypt(plaintext: &str) -> io::Result<String> {
    let secret = load_or_create_secret()?;

    // Generate an 8-byte random nonce
    let mut nonce = [0u8; 8];
    rand::rng().fill_bytes(&mut nonce);

    // Generate the keystream and XOR
    let keystream = derive_keystream(&secret, &nonce, plaintext.len());
    let ciphertext: Vec<u8> = plaintext
        .bytes()
        .zip(keystream.iter())
        .map(|(p, k)| p ^ k)
        .collect();

    // Concatenate nonce + ciphertext
    let mut payload = Vec::with_capacity(nonce.len() + ciphertext.len());
    payload.extend_from_slice(&nonce);
    payload.extend_from_slice(&ciphertext);

    Ok(format!("enc:{}", B64.encode(&payload)))
}

/// Decrypts an `enc:<base64>` string and returns the plaintext
pub fn decrypt(encoded: &str) -> io::Result<String> {
    let payload_b64 = encoded
        .strip_prefix("enc:")
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "missing 'enc:' prefix"))?;

    let payload = B64.decode(payload_b64).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("base64 decode error: {e}"),
        )
    })?;

    if payload.len() < 8 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "payload too short (expected at least 8 bytes for nonce)",
        ));
    }

    let (nonce, ciphertext) = payload.split_at(8);
    let secret = load_or_create_secret()?;

    // Generate the keystream and XOR
    let keystream = derive_keystream(&secret, nonce, ciphertext.len());
    let plaintext: Vec<u8> = ciphertext
        .iter()
        .zip(keystream.iter())
        .map(|(c, k)| c ^ k)
        .collect();

    String::from_utf8(plaintext)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("invalid UTF-8: {e}")))
}

/// Checks whether a string is in encrypted format
pub fn is_encrypted(s: &str) -> bool {
    s.starts_with("enc:")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;

    fn make_temp_config_dir() -> PathBuf {
        let dir = std::env::temp_dir().join(format!("configw_test_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_roundtrip() {
        let dir = make_temp_config_dir();
        // SAFETY: the environment variable is set only in this test and does not affect other tests
        unsafe { env::set_var("CONFIGW_PATH", dir.to_str().unwrap()) };

        let plaintext = "my-secret-api-key-12345";
        let encrypted = encrypt(plaintext).unwrap();

        assert!(encrypted.starts_with("enc:"));
        assert_ne!(encrypted, format!("enc:{}", plaintext));

        let decrypted = decrypt(&encrypted).unwrap();
        assert_eq!(decrypted, plaintext);

        // Each encryption produces different ciphertext (random nonce)
        let encrypted2 = encrypt(plaintext).unwrap();
        assert_ne!(encrypted, encrypted2);

        let decrypted2 = decrypt(&encrypted2).unwrap();
        assert_eq!(decrypted2, plaintext);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_is_encrypted() {
        assert!(is_encrypted("enc:abc123"));
        assert!(!is_encrypted("plain-key"));
        assert!(!is_encrypted("enc"));
    }

    #[test]
    fn test_decrypt_invalid_format() {
        assert!(decrypt("no-prefix").is_err());
        assert!(decrypt("enc:").is_err());
        assert!(decrypt("enc:not-valid-base64!!!").is_err());
    }
}
