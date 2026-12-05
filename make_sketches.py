"""Rasterize the three original, programmatically drawn demo sketches."""
import math
from pathlib import Path
import struct
import zlib

SIZE = 512
SKETCHES = {
    "lighthouse": [
        [(175,389),(209,204),(292,204),(332,389),(175,389)],
        [(197,207),(197,185),(309,185),(309,207),(197,207)],
        [(208,185),(208,128),(298,128),(298,185)],
        [(191,129),(252,79),(315,129),(191,129)],
        [(239,129),(239,185)], [(267,129),(267,185)],
        [(238,389),(238,341),(269,341),(269,389)],
        [(245,276),(245,249),(263,249),(263,276),(245,276)],
        [(49,425),(120,410),(162,424),(234,416),(309,428),(384,405),(470,426)],
        [(64,454),(130,448),(188,453)],[(323,454),(397,442),(459,449)],
    ],
    "robot": [
        [(155,152),(173,134),(327,134),(347,153),(347,242),(327,260),(174,260),(155,242),(155,152)],
        [(253,134),(253,86),(283,70)], [(232,260),(232,279),(274,279),(274,261)],
        [(185,279),(320,279),(330,372),(314,392),(189,392),(173,372),(185,279)],
        [(183,299),(139,310),(131,360),(148,368),(166,343),(177,344)],
        [(323,298),(365,309),(376,357),(356,366),(339,344),(326,344)],
        [(215,392),(215,417),(178,423),(176,447),(237,446),(239,392)],
        [(272,392),(272,446),(333,446),(330,423),(294,416),(293,392)],
        [(223,226),(282,226)], [(216,326),(290,326),(290,355),(216,355),(216,326)],
    ],
    "kettle": [
        [(151,272),(162,243),(198,229),(295,228),(332,244),(350,281),(353,323),(338,361),(309,382),(187,382),(157,361),(144,323),(151,272)],
        [(170,245),(170,188),(187,149),(215,130),(258,124),(299,137),(324,168),(331,243)],
        [(188,235),(188,194),(202,166),(226,151),(257,145),(286,157),(306,180),(311,235)],
        [(348,274),(373,271),(408,230),(450,217),(451,237),(429,249),(390,312),(355,324)],
        [(197,228),(214,206),(287,206),(305,228)],
        [(231,206),(231,190),(272,190),(272,206)],
        [(164,403),(331,403)],
    ],
}


def circle(x, y, radius):
    return [(round(x + radius * math.cos(angle * math.tau / 32)),
             round(y + radius * math.sin(angle * math.tau / 32))) for angle in range(33)]


SKETCHES["robot"].extend([circle(210, 192, 22), circle(289, 192, 22), circle(289, 67, 11)])


def write_sketch(path, strokes):
    pixels = bytearray([255] * (SIZE * SIZE))
    for stroke in strokes:
        for (x1, y1), (x2, y2) in zip(stroke, stroke[1:]):
            steps = max(abs(x2 - x1), abs(y2 - y1), 1)
            for i in range(steps + 1):
                x = round(x1 + (x2 - x1) * i / steps)
                y = round(y1 + (y2 - y1) * i / steps)
                for dy in range(-2, 3):
                    for dx in range(-2, 3):
                        if dx * dx + dy * dy <= 5:
                            pixels[(y + dy) * SIZE + x + dx] = 24

    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

    rows = b"".join(b"\0" + pixels[i:i + SIZE] for i in range(0, len(pixels), SIZE))
    header = struct.pack(">IIBBBBB", SIZE, SIZE, 8, 0, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
                     chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    directory.mkdir(exist_ok=True)
    for name, strokes in SKETCHES.items():
        write_sketch(directory / f"{name}.png", strokes)
