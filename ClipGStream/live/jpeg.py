"""Cheap MJPEG frame handling for the live server: no decoding, only a walk over the JPEG marker segments.

UVC webcams in MJPEG mode usually omit the Huffman tables (no DHT segment): the MJPEG convention is that the decoder
uses the standard tables of the JPEG spec (Annex K). Pillow / libjpeg, which the training pipeline decodes with
(utils/jpeg_pool.py), reject such a file, so fix_frame() inserts the standard tables before the scan.
"""
import struct

# the four standard tables (DC/AC luminance, DC/AC chrominance) in one DHT segment, as libjpeg writes them (420 bytes)
STD_DHT = bytes.fromhex(
    'ffc401a20000010501010101010100000000000000000102030405060708090a0b100002010303020403050504040000'
    '017d01020300041105122131410613516107227114328191a1082342b1c11552d1f02433627282090a161718191a2526'
    '2728292a3435363738393a434445464748494a535455565758595a636465666768696a737475767778797a8384858687'
    '88898a92939495969798999aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9da'
    'e1e2e3e4e5e6e7e8e9eaf1f2f3f4f5f6f7f8f9fa0100030101010101010101010000000000000102030405060708090a'
    '0b1100020102040403040705040400010277000102031104052131061241510761711322328108144291a1b1c1092333'
    '52f0156272d10a162434e125f11718191a262728292a35363738393a434445464748494a535455565758595a63646566'
    '6768696a737475767778797a82838485868788898a92939495969798999aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9ba'
    'c2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae2e3e4e5e6e7e8e9eaf2f3f4f5f6f7f8f9fa')
assert len(STD_DHT) == 420

_SOF = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
_NO_LENGTH = {0x01} | set(range(0xD0, 0xD8))   # TEM, RST0-7


class BadFrame(ValueError):
    pass


def inspect(data) -> tuple[bool, int, tuple[int, int] | None]:
    """Walk the header segments up to the scan: (has DHT, offset of the SOS marker, (width, height) from the SOF)."""
    n = len(data)
    if n < 4 or data[0] != 0xFF or data[1] != 0xD8:
        raise BadFrame('no SOI marker')
    i, has_dht, size = 2, False, None
    while i + 4 <= n:
        if data[i] != 0xFF:
            raise BadFrame(f'expected a marker at byte {i}')
        m = data[i + 1]
        if m == 0xFF:                       # fill byte
            i += 1
            continue
        if m in _NO_LENGTH:
            i += 2
            continue
        if m == 0xDA:
            return has_dht, i, size
        if m == 0xD9:
            raise BadFrame('EOI before the scan')
        L = (data[i + 2] << 8) | data[i + 3]
        if L < 2:
            raise BadFrame(f'segment length {L} at byte {i}')
        if m == 0xC4:
            has_dht = True
        elif m in _SOF and i + 9 <= n:
            h, w = struct.unpack_from('>HH', data, i + 5)
            size = (w, h)
        i += 2 + L
    raise BadFrame('no SOS marker')


def fix_frame(data: bytes) -> tuple[bytes, tuple[int, int] | None, bool]:
    """A frame as Pillow decodes it: checked for SOI/SOS/EOI, trailing padding after EOI cut, standard Huffman tables
    inserted if missing. Returns (jpeg, (width, height) or None, whether tables were inserted); raises BadFrame."""
    has_dht, sos, size = inspect(data)
    e = data.rfind(b'\xff\xd9', max(sos, len(data) - 256))   # truncated frames (USB packet loss) lack the EOI
    if e < 0:
        raise BadFrame('no EOI marker (truncated frame)')
    if e + 2 != len(data):
        data = data[:e + 2]
    if has_dht:
        return data, size, False
    return data[:sos] + STD_DHT + data[sos:], size, True
