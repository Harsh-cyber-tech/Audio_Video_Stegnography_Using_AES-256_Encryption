"""
video_audio_steg.py — Video-based Audio Steganography with AES-256 Encryption
==============================================================================
Hides encrypted audio inside video frames using LSB steganography.

Requirements:
    pip install opencv-python numpy pycryptodome tqdm

External tool required:
    FFmpeg must be installed and on PATH
    → https://ffmpeg.org/download.html

Usage:
    # Embed audio into video:
    python video_audio_steg.py embed \
        --video  input.mp4 \
        --audio  secret.mp3 \
        --output stego_output.mp4 \
        --password "your_secret_password"

    # Extract audio from stego video:
    python video_audio_steg.py extract \
        --video  stego_output.mp4 \
        --output recovered_audio.mp3 \
        --password "your_secret_password"
"""

import cv2
import numpy as np
import os
import sys
import struct
import hashlib
import argparse
import subprocess
import tempfile
import shutil
from pathlib import Path
from tqdm import tqdm

# ── AES-256-CBC via pycryptodome ──────────────────────────────────────────────
try:
    from Crypto.Cipher import AES
    from Crypto.Random import get_random_bytes
    CRYPTO_AVAILABLE = True
except ImportError:
    CRYPTO_AVAILABLE = False


# ═══════════════════════════════════════════════════════════════════════════════
#  CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════════

MAGIC           = b"VSTG"      # 4-byte magic marker
HEADER_VERSION  = 1            # protocol version
LSB_BITS        = 2            # bits per channel to use (1 = invisible, 2 = more capacity)
CHANNELS        = 3            # R, G, B  (skip alpha)
HEADER_SIZE     = 32           # bytes: magic(4) + version(1) + flags(1) + ext_len(1)
                               #        + ext(16) + payload_len(8) + reserved(1)


# ═══════════════════════════════════════════════════════════════════════════════
#  CRYPTO HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def derive_key(password: str, salt: bytes) -> bytes:
    """Derive a 32-byte AES-256 key from password using PBKDF2."""
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations=200_000, dklen=32)


def encrypt(data: bytes, password: str) -> bytes:
    """
    AES-256-CBC encrypt.
    Output layout: salt(16) | iv(16) | ciphertext (PKCS7 padded)
    """
    if not CRYPTO_AVAILABLE:
        raise RuntimeError("pycryptodome not installed. Run: pip install pycryptodome")
    salt = get_random_bytes(16)
    key  = derive_key(password, salt)
    iv   = get_random_bytes(16)
    cipher = AES.new(key, AES.MODE_CBC, iv)
    # PKCS7 padding
    pad_len = 16 - (len(data) % 16)
    data += bytes([pad_len] * pad_len)
    return salt + iv + cipher.encrypt(data)


def decrypt(data: bytes, password: str) -> bytes:
    """AES-256-CBC decrypt and remove PKCS7 padding."""
    if not CRYPTO_AVAILABLE:
        raise RuntimeError("pycryptodome not installed. Run: pip install pycryptodome")
    salt       = data[:16]
    iv         = data[16:32]
    ciphertext = data[32:]
    key    = derive_key(password, salt)
    cipher = AES.new(key, AES.MODE_CBC, iv)
    plain  = cipher.decrypt(ciphertext)
    # Remove PKCS7 padding
    pad_len = plain[-1]
    if pad_len < 1 or pad_len > 16:
        raise ValueError("Decryption failed — wrong password or corrupted data.")
    return plain[:-pad_len]


# ═══════════════════════════════════════════════════════════════════════════════
#  HEADER
# ═══════════════════════════════════════════════════════════════════════════════

def build_header(payload_len: int, ext: str, encrypted: bool) -> bytes:
    """
    Header layout (32 bytes):
      [0:4]   magic      = b"VSTG"
      [4]     version    = 1
      [5]     flags      = bit0: encrypted
      [6]     ext_len    = length of file extension string (max 16)
      [7:23]  ext        = extension bytes, zero-padded to 16 bytes
      [23:31] payload_len = uint64 little-endian
      [31]    reserved   = 0x00
    """
    ext_bytes = ext.encode()[:16].ljust(16, b'\x00')
    flags = 0x01 if encrypted else 0x00
    header = struct.pack(
        "<4sBBB16sQB",
        MAGIC,
        HEADER_VERSION,
        flags,
        len(ext.encode()),
        ext_bytes,
        payload_len,
        0x00
    )
    assert len(header) == HEADER_SIZE, f"Header size mismatch: {len(header)}"
    return header


def parse_header(data: bytes) -> dict:
    """Parse the 32-byte header. Returns dict or raises ValueError."""
    if len(data) < HEADER_SIZE:
        raise ValueError("Data too short to contain a valid header.")
    magic, version, flags, ext_len, ext_raw, payload_len, _ = struct.unpack(
        "<4sBBB16sQB", data[:HEADER_SIZE]
    )
    if magic != MAGIC:
        raise ValueError(f"Invalid magic bytes: {magic!r}. Is this a stego video?")
    ext = ext_raw[:ext_len].decode(errors="replace")
    return {
        "version":     version,
        "encrypted":   bool(flags & 0x01),
        "ext":         ext,
        "payload_len": payload_len,
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  LSB ENCODE / DECODE
# ═══════════════════════════════════════════════════════════════════════════════

def frame_capacity_bytes(frame: np.ndarray) -> int:
    """How many bytes can be hidden in one frame using LSB_BITS per channel."""
    h, w, _ = frame.shape
    total_bits = h * w * CHANNELS * LSB_BITS
    return total_bits // 8


def embed_bytes_in_frame(frame: np.ndarray, data: bytes, offset: int) -> tuple[np.ndarray, int]:
    """
    Embed `data` starting at bit `offset` into `frame`.
    Returns (modified_frame, new_offset).
    offset is counted in bits within the flat data stream.
    """
    frame = frame.astype(np.uint8).copy()
    h, w, c = frame.shape
    flat = frame[:, :, :CHANNELS].reshape(-1)   # R,G,B flattened

    data_bits   = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
    total_bits  = len(data_bits)
    bits_written = 0
    mask         = (1 << LSB_BITS) - 1          # e.g. 0b11 for LSB_BITS=2

    px_idx = offset // LSB_BITS                 # which channel pixel we're at
    sub    = offset % LSB_BITS                  # which sub-bit within that slot

    while bits_written < total_bits and px_idx < len(flat):
        bits_available = LSB_BITS - sub
        bits_to_write  = min(bits_available, total_bits - bits_written)
        chunk = 0
        for i in range(bits_to_write):
            chunk = (chunk << 1) | int(data_bits[bits_written + i])
        # Shift chunk if we have remaining sub-bits
        shift = bits_available - bits_to_write
        chunk <<= shift
        sub_mask = ((1 << bits_to_write) - 1) << shift
        flat[px_idx] = np.uint8(int(flat[px_idx]) & (~sub_mask & 0xFF) | (chunk & sub_mask & 0xFF))
        bits_written += bits_to_write
        sub += bits_to_write
        if sub >= LSB_BITS:
            sub = 0
            px_idx += 1

    frame[:, :, :CHANNELS] = flat.reshape(h, w, CHANNELS)
    new_offset = px_idx * LSB_BITS + sub
    return frame, new_offset


def extract_bytes_from_frame(frame: np.ndarray, offset: int, num_bytes: int) -> tuple[bytes, int]:
    """
    Extract `num_bytes` bytes starting at bit `offset` from `frame`.
    Returns (bytes_extracted, new_offset).
    """
    h, w, c = frame.shape
    flat = frame[:, :, :CHANNELS].reshape(-1)

    bits_needed = num_bytes * 8
    bits_read   = 0
    result_bits = []
    mask        = (1 << LSB_BITS) - 1
    px_idx      = offset // LSB_BITS
    sub         = offset % LSB_BITS

    while bits_read < bits_needed and px_idx < len(flat):
        bits_available = LSB_BITS - sub
        bits_to_read   = min(bits_available, bits_needed - bits_read)
        chunk = (flat[px_idx] >> (bits_available - bits_to_read)) & ((1 << bits_to_read) - 1)
        for i in range(bits_to_read - 1, -1, -1):
            result_bits.append((chunk >> i) & 1)
        bits_read += bits_to_read
        sub += bits_to_read
        if sub >= LSB_BITS:
            sub = 0
            px_idx += 1

    if len(result_bits) < bits_needed:
        raise ValueError("Not enough data in frame to extract requested bytes.")

    byte_array = np.packbits(result_bits[:bits_needed])
    return bytes(byte_array), px_idx * LSB_BITS + sub


# ═══════════════════════════════════════════════════════════════════════════════
#  FFMPEG HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def check_ffmpeg():
    if shutil.which("ffmpeg") is None:
        print("ERROR: ffmpeg not found on PATH.")
        print("Install from https://ffmpeg.org/download.html and add to PATH.")
        sys.exit(1)


def get_video_info(path: str) -> dict:
    """Get fps and frame count via ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=r_frame_rate,nb_frames,width,height",
        "-of", "default=noprint_wrappers=1",
        path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    info = {}
    for line in result.stdout.strip().splitlines():
        k, v = line.split("=", 1)
        info[k.strip()] = v.strip()

    # Parse fps (may be a fraction like "30000/1001")
    fps_raw = info.get("r_frame_rate", "30/1")
    num, den = fps_raw.split("/")
    info["fps"] = float(num) / float(den)

    nb = info.get("nb_frames", "")
    info["frame_count"] = int(nb) if nb.isdigit() else None
    info["width"]  = int(info.get("width", 0))
    info["height"] = int(info.get("height", 0))
    return info


def extract_frames(video_path: str, frame_dir: str) -> int:
    """Extract all frames as lossless PNG. Returns frame count."""
    os.makedirs(frame_dir, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-q:v", "1",
        os.path.join(frame_dir, "frame_%06d.png")
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return len(list(Path(frame_dir).glob("frame_*.png")))





# ═══════════════════════════════════════════════════════════════════════════════
#  EMBED
# ═══════════════════════════════════════════════════════════════════════════════

def embed(video_path: str, audio_path: str, output_path: str, password: str | None):
    check_ffmpeg()

    print(f"\n[1/5] Reading audio: {audio_path}")
    with open(audio_path, "rb") as f:
        audio_data = f.read()
    ext = Path(audio_path).suffix.lstrip(".")
    print(f"      Audio size : {len(audio_data):,} bytes | format: {ext}")

    # Encrypt
    if password:
        if not CRYPTO_AVAILABLE:
            print("WARNING: pycryptodome not installed. Embedding without encryption.")
            payload   = audio_data
            encrypted = False
        else:
            print("[2/5] Encrypting audio with AES-256-CBC…")
            payload   = encrypt(audio_data, password)
            encrypted = True
            print(f"      Encrypted size: {len(payload):,} bytes")
    else:
        payload   = audio_data
        encrypted = False
        print("[2/5] No password provided — skipping encryption.")

    header      = build_header(len(payload), ext, encrypted)
    full_payload = header + payload
    total_bytes  = len(full_payload)
    print(f"      Total to embed: {total_bytes:,} bytes ({total_bytes/1024:.1f} KB)")

    # Extract frames
    tmpdir = tempfile.mkdtemp(prefix="vsteg_")
    frame_dir = os.path.join(tmpdir, "frames")
    out_frame_dir = os.path.join(tmpdir, "out_frames")
    os.makedirs(out_frame_dir, exist_ok=True)

    try:
        print(f"[3/5] Extracting frames from video…")
        info        = get_video_info(video_path)
        frame_count = extract_frames(video_path, frame_dir)
        fps         = info["fps"]
        print(f"      {frame_count} frames extracted | {info['width']}×{info['height']} @ {fps:.2f} fps")

        # Capacity check
        sample_frame = cv2.imread(os.path.join(frame_dir, "frame_000001.png"))
        cap_per_frame = frame_capacity_bytes(sample_frame)
        total_capacity = cap_per_frame * frame_count
        print(f"      Capacity: {cap_per_frame:,} B/frame × {frame_count} frames = {total_capacity:,} B total")

        if total_bytes > total_capacity:
            print(f"\nERROR: Payload ({total_bytes:,} B) exceeds total video capacity ({total_capacity:,} B).")
            print("       Use a longer/higher-res video, or compress your audio.")
            shutil.rmtree(tmpdir)
            sys.exit(1)

        print(f"      Using {total_bytes/total_capacity*100:.1f}% of available capacity")

        # Embed
        print(f"[4/5] Embedding data across frames…")
        frames = sorted(Path(frame_dir).glob("frame_*.png"))
        bit_offset    = 0
        byte_cursor   = 0
        payload_bytes = len(full_payload)

        for i, frame_path in enumerate(tqdm(frames, unit="frame")):
            frame = cv2.imread(str(frame_path))
            if byte_cursor >= payload_bytes:
                # No more data — copy frame unchanged
                cv2.imwrite(str(Path(out_frame_dir) / frame_path.name), frame)
                continue

            cap = frame_capacity_bytes(frame)
            bytes_this_frame = min(cap, payload_bytes - byte_cursor)
            chunk = full_payload[byte_cursor : byte_cursor + bytes_this_frame]
            modified_frame, bit_offset = embed_bytes_in_frame(frame, chunk, 0)
            cv2.imwrite(str(Path(out_frame_dir) / frame_path.name), modified_frame)
            byte_cursor += bytes_this_frame

        print(f"[5/5] Reassembling stego video…")
        mkv_output = output_path.replace(".mp4", ".mkv")

        # Step A: Encode stego frames as lossless FFV1 video (no audio yet)
        tmp_video = os.path.join(tmpdir, "stego_noaudio.mkv")
        cmd_frames = [
            "ffmpeg", "-y",
            "-framerate", str(fps),
            "-i", os.path.join(out_frame_dir, "frame_%06d.png"),
            "-c:v", "ffv1",
            "-level", "3",
            "-threads", "4",
            tmp_video
        ]
        subprocess.run(cmd_frames, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"      Stego frames encoded.")

        # Step B: Check if original video has audio
        probe_cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=codec_type",
            "-of", "default=noprint_wrappers=1",
            video_path
        ]
        probe = subprocess.run(probe_cmd, capture_output=True, text=True)
        has_audio = "audio" in probe.stdout

        if has_audio:
            # Step C: Merge stego video + original audio into final MKV
            cmd_merge = [
                "ffmpeg", "-y",
                "-i", tmp_video,      # stego video (no audio)
                "-i", video_path,     # original video (for audio only)
                "-map", "0:v:0",      # video from stego frames
                "-map", "1:a:0",      # audio from original video
                "-c:v", "copy",       # copy video stream as-is (no re-encode)
                "-c:a", "copy",       # copy audio stream as-is
                "-shortest",
                mkv_output
            ]
            subprocess.run(cmd_merge, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"      Original audio track merged successfully.")
        else:
            # No audio in original — just rename
            shutil.move(tmp_video, mkv_output)
            print(f"      No audio track found in original video.")

        print(f"\n✓ Done! Stego video saved to: {mkv_output}")
        print(f"  The video looks identical to the original but carries hidden audio.")

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  EXTRACT
# ═══════════════════════════════════════════════════════════════════════════════

def extract(video_path: str, output_path: str, password: str | None):
    check_ffmpeg()

    tmpdir    = tempfile.mkdtemp(prefix="vsteg_")
    frame_dir = os.path.join(tmpdir, "frames")

    try:
        print(f"\n[1/4] Extracting frames from stego video…")
        frame_count = extract_frames(video_path, frame_dir)
        info        = get_video_info(video_path)
        print(f"      {frame_count} frames | {info['width']}×{info['height']} @ {info['fps']:.2f} fps")

        frames = sorted(Path(frame_dir).glob("frame_*.png"))

        # ── Step 1: Read the 32-byte header from the first frame ──────────────
        print(f"[2/4] Reading header from frame 1…")
        first_frame = cv2.imread(str(frames[0]))
        header_bytes, _ = extract_bytes_from_frame(first_frame, 0, HEADER_SIZE)
        hdr = parse_header(header_bytes)
        print(f"      Format   : {hdr['ext']}")
        print(f"      Encrypted: {hdr['encrypted']}")
        print(f"      Payload  : {hdr['payload_len']:,} bytes")

        if hdr["encrypted"] and not password:
            print("\nERROR: This video contains encrypted audio. Provide --password.")
            sys.exit(1)

        if hdr["encrypted"] and not CRYPTO_AVAILABLE:
            print("\nERROR: pycryptodome not installed. Run: pip install pycryptodome")
            sys.exit(1)

        # ── Step 2: Read full payload across frames ────────────────────────────
        print(f"[3/4] Extracting payload from frames…")
        total_needed  = HEADER_SIZE + hdr["payload_len"]
        collected     = bytearray(header_bytes)
        bytes_needed  = hdr["payload_len"]
        bytes_read    = 0

        # Skip header bytes already read from frame 0
        # Remaining bytes needed from remaining frames (and possibly more of frame 0)
        cap0     = frame_capacity_bytes(first_frame)
        already  = HEADER_SIZE                    # bytes already consumed from frame 0
        remaining_in_frame0 = cap0 - already

        if bytes_needed <= remaining_in_frame0:
            chunk, _ = extract_bytes_from_frame(first_frame, HEADER_SIZE * 8, bytes_needed)
            collected.extend(chunk)
            bytes_read = bytes_needed
        else:
            # Read remainder of frame 0
            chunk, _ = extract_bytes_from_frame(first_frame, HEADER_SIZE * 8, remaining_in_frame0)
            collected.extend(chunk)
            bytes_read = remaining_in_frame0

            for frame_path in tqdm(frames[1:], unit="frame"):
                if bytes_read >= bytes_needed:
                    break
                frame = cv2.imread(str(frame_path))
                cap   = frame_capacity_bytes(frame)
                to_read = min(cap, bytes_needed - bytes_read)
                chunk, _ = extract_bytes_from_frame(frame, 0, to_read)
                collected.extend(chunk)
                bytes_read += to_read

        raw_payload = bytes(collected[HEADER_SIZE:])

        # ── Step 3: Decrypt ───────────────────────────────────────────────────
        if hdr["encrypted"]:
            print(f"[4/4] Decrypting with AES-256-CBC…")
            try:
                audio_data = decrypt(raw_payload, password)
            except Exception as e:
                print(f"\nERROR: Decryption failed — {e}")
                sys.exit(1)
        else:
            audio_data = raw_payload
            print(f"[4/4] No encryption — writing raw audio.")

        # ── Step 4: Write output ──────────────────────────────────────────────
        out = output_path
        if not out.endswith(f".{hdr['ext']}"):
            out = f"{os.path.splitext(output_path)[0]}.{hdr['ext']}"

        with open(out, "wb") as f:
            f.write(audio_data)

        print(f"\n✓ Done! Audio extracted to: {out}")
        print(f"  Size: {len(audio_data):,} bytes")

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Video Audio Steganography with AES-256 Encryption",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # embed
    p_embed = sub.add_parser("embed", help="Hide audio inside a video")
    p_embed.add_argument("--video",    required=True, help="Input video file")
    p_embed.add_argument("--audio",    required=True, help="Audio file to hide")
    p_embed.add_argument("--output",   required=True, help="Output stego video path (.mp4)")
    p_embed.add_argument("--password", default=None,  help="Encryption password (optional but recommended)")
    p_embed.add_argument("--lsb-bits", type=int, default=2, choices=[1, 2], help="LSB bits per channel (1=invisible, 2=more capacity)")

    # extract
    p_ext = sub.add_parser("extract", help="Extract hidden audio from a stego video")
    p_ext.add_argument("--video",    required=True, help="Stego video file")
    p_ext.add_argument("--output",   required=True, help="Output audio file path")
    p_ext.add_argument("--password", default=None,  help="Decryption password (if encrypted)")

    args = parser.parse_args()

    global LSB_BITS
    if hasattr(args, "lsb_bits"):
        LSB_BITS = args.lsb_bits

    if args.command == "embed":
        embed(args.video, args.audio, args.output, args.password)
    elif args.command == "extract":
        extract(args.video, args.output, args.password)


if __name__ == "__main__":
    main()
