//! The user's Gemini API key, encrypted with Windows' data protection (DPAPI): only this Windows account on this PC can
//! read it back. It has its own file, so it is never part of the settings, and is never logged.

use std::path::{Path, PathBuf};

use windows_sys::Win32::Foundation::LocalFree;
use windows_sys::Win32::Security::Cryptography::{CryptProtectData, CryptUnprotectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB};

fn path(dir: &Path) -> PathBuf {
    dir.join("gemini.key")
}

pub fn load(dir: &Path) -> Option<String> {
    let plain = crypt(&std::fs::read(path(dir)).ok()?, false)?;
    String::from_utf8(plain).ok().filter(|k| !k.is_empty())
}

pub fn save(dir: &Path, key: &str) -> Result<(), String> {
    let sealed = crypt(key.as_bytes(), true).ok_or("Windows couldn't encrypt the key.")?;
    std::fs::write(path(dir), sealed).map_err(|e| format!("Couldn't save the key: {e}"))
}

pub fn remove(dir: &Path) {
    let _ = std::fs::remove_file(path(dir));
}

fn crypt(data: &[u8], protect: bool) -> Option<Vec<u8>> {
    let input = CRYPT_INTEGER_BLOB { cbData: data.len() as u32, pbData: data.as_ptr() as *mut u8 };
    let mut output = CRYPT_INTEGER_BLOB { cbData: 0, pbData: std::ptr::null_mut() };
    let (none, no_text) = (std::ptr::null(), std::ptr::null());
    unsafe {
        let ok = if protect {
            CryptProtectData(&input, no_text, none, std::ptr::null(), std::ptr::null(), CRYPTPROTECT_UI_FORBIDDEN, &mut output)
        } else {
            CryptUnprotectData(&input, std::ptr::null_mut(), none, std::ptr::null(), std::ptr::null(), CRYPTPROTECT_UI_FORBIDDEN, &mut output)
        };
        if ok == 0 || output.pbData.is_null() {
            return None;
        }
        let out = std::slice::from_raw_parts(output.pbData, output.cbData as usize).to_vec();
        LocalFree(output.pbData as _);
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_key_comes_back_and_is_not_readable_in_the_file() {
        let dir = std::env::temp_dir().join(format!("hamsa-key-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(load(&dir), None);
        save(&dir, "test-key-123").unwrap();
        let raw = std::fs::read(path(&dir)).unwrap();
        assert!(!raw.windows(8).any(|w| w == b"test-key"));
        assert_eq!(load(&dir).as_deref(), Some("test-key-123"));
        remove(&dir);
        assert_eq!(load(&dir), None);
        let _ = std::fs::remove_dir_all(dir);
    }
}
