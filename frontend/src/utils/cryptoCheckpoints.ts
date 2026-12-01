/** Browser-side WebCrypto AES-GCM helper for client-encrypted export bundles & local scratch backups. */

export interface EncryptedBundle {
  cipher: 'AES-GCM-256';
  iv_b64: string;
  ciphertext_b64: string;
  key_b64: string;
  created_at: string;
}

function toBase64(bytes: Uint8Array): string {
  let binary = '';
  for (let i = 0; i < bytes.length; i += 1) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary);
}

export async function encryptPayloadClientSide(plaintext: string): Promise<EncryptedBundle> {
  const key = await crypto.subtle.generateKey({ name: 'AES-GCM', length: 256 }, true, [
    'encrypt',
    'decrypt',
  ]);
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const encoded = new TextEncoder().encode(plaintext);
  const cipherBuf = await crypto.subtle.encrypt({ name: 'AES-GCM', iv }, key, encoded);
  const rawKey = new Uint8Array(await crypto.subtle.exportKey('raw', key));
  return {
    cipher: 'AES-GCM-256',
    iv_b64: toBase64(iv),
    ciphertext_b64: toBase64(new Uint8Array(cipherBuf)),
    key_b64: toBase64(rawKey),
    created_at: new Date().toISOString(),
  };
}
