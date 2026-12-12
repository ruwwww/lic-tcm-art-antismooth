"""Compare the batch codec with eager FP16 on all padded tiles in a folder."""
import argparse
import csv
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import TCM
from models.batch import TileCodec
from batch_tcm import _input, _load, _regions


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("images", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = TCM().cuda().eval()
    model.load_checkpoint(args.checkpoint)
    model.update(force=True)
    model.enable_mixed_transforms(torch.float16)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["image", "tiles", "stream_matches", "tensor_matches", "identical_container"])
    total = failures = 0
    for path in sorted(args.images.rglob("*")):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"} or not path.is_file():
            continue
        image, payload = _load(path, True)
        count = len(payload["tiles"])
        ref = dict(payload, tiles=[None] * count)
        by_size = defaultdict(list)
        for i, (size, box, pad) in enumerate(_regions(*image.size, payload["step"])):
            by_size[size].append((i, box, pad))
        streams = tensors = 0
        for size, tasks in by_size.items():
            # The eager reference needs its own scratch space. Keep just
            # one shape's graph buffers alive alongside it.
            codec = TileCodec(model, size)
            for start in range(0, len(tasks), 8):
                group = tasks[start:start+8]
                tiles = [_input(image, box, pad).cuda() for _, box, pad in group]
                encoded = list(codec.compress_many(tiles))
                decoded = list(codec.decompress_many(encoded))
                for (i, _, _), x, item, out in zip(group, tiles, encoded, decoded, strict=True):
                    eager = model.compress(x)
                    expected = model.decompress(**eager)["x_hat"]
                    streams += item == eager
                    tensors += torch.equal(out.contiguous().view(torch.uint8),
                                           expected.contiguous().view(torch.uint8))
                    ref["tiles"][i] = (eager["strings"], eager["shape"])
                    payload["tiles"][i] = (item["strings"], item["shape"])
            del codec
        image.close()
        same = pickle.dumps(payload) == pickle.dumps(ref)
        writer.writerow([path.relative_to(args.images), count, streams, tensors, same])
        sys.stdout.flush()
        total += count
        failures += not (streams == tensors == count and same)
    if not total:
        parser.error("No supported images")
    if failures:
        raise SystemExit(f"{failures} files differ from eager FP16")


if __name__ == "__main__":
    main()
