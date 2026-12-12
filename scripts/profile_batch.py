"""Compare full FP16 stream round trips on resident artwork tiles."""
import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import TCM
from models.batch import TileCodec


def clock():
    torch.cuda.synchronize()
    return perf_counter()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("images", type=Path)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = TCM().cuda().eval()
    model.load_checkpoint(args.checkpoint)
    model.update(force=True)
    model.enable_mixed_transforms(torch.float16)
    tiles = []
    for path in sorted(args.images.iterdir()):
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            with Image.open(path) as image:
                patch = image.convert("RGB").crop((0, 0, 1024, 1024))
                tiles.append(to_tensor(patch).unsqueeze(0).cuda())
            if len(tiles) == args.limit:
                break
    if not tiles:
        parser.error("No supported images")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["mode", "tiles", "run", "encode_ms_per_tile", "decode_ms_per_tile",
                     "stream_matches", "tensor_matches", "peak_allocated_mib"])
    for mode in ("eager", "graphs", "fused"):
        if mode == "eager":
            encode = lambda xs: [model.compress(x) for x in xs]
            decode = lambda items: [model.decompress(**item)["x_hat"] for item in items]
        else:
            codec = TileCodec(model, fused=mode == "fused")
            encode, decode = codec.compress_many, codec.decompress_many

        for count in dict.fromkeys((len(tiles), 1)):
            batch = tiles[:count]
            for run in range(args.repeat + 1):
                torch.cuda.reset_peak_memory_stats()
                start = clock()
                encoded = list(encode(batch))
                middle = clock()
                decoded = list(decode(encoded))
                end = clock()
                peak = torch.cuda.max_memory_allocated() // 2**20
                if mode == "eager" and run == 0 and count == len(tiles):
                    streams = encoded
                    reference = [x.cpu() for x in decoded]
                writer.writerow([mode, count, run, round((middle-start)*1000/count, 3),
                                 round((end-middle)*1000/count, 3),
                                 sum(x == y for x, y in zip(streams, encoded)),
                                 sum(torch.equal(x, y.cpu()) for x, y in zip(reference, decoded)), peak])
                sys.stdout.flush()
                del encoded, decoded
        del encode, decode
        if mode != "eager":
            del codec


if __name__ == "__main__":
    main()
