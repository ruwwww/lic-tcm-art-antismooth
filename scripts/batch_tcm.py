"""Stream artwork folders through the CUDA FP16 codec without computing metrics."""
import argparse
import os
import pickle
import sys
import tempfile
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import TCM
from models.batch import TileCodec


class _Container(pickle.Unpickler):
    """The demo writes simple containers with torch.Size as the only class."""

    def find_class(self, module, name):
        if (module, name) == ("torch", "Size"):
            return torch.Size
        raise pickle.UnpicklingError("Unexpected object in TCM file")


def _regions(width, height, step):
    for y in range(0, height, step):
        for x in range(0, width, step):
            w, h = min(step, width - x), min(step, height - y)
            dw, dh = -w % 512, -h % 512
            pad = (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2)
            yield (h + dh, w + dw), (x, y, x + w, y + h), pad


def _publish(path, save):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            save(f)
            f.close()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def _load(source, encode):
    if encode:
        with Image.open(source) as im:
            image = im.convert("RGB")
        w, h = image.size
        step = 1024 if max(w, h) > 1536 else max(w, h)
        count = ((w + step - 1) // step) * ((h + step - 1) // step)
        return image, dict(w=w, h=h, step=step, tiles=[None] * count)
    with source.open("rb") as f:
        payload = _Container(f).load()
    w, h, step = payload["w"], payload["h"], payload["step"]
    if not all(type(n) is int and n > 0 for n in (w, h, step)) or step > 1536:
        raise ValueError(f"Invalid image geometry in {source}")
    if len(payload["tiles"]) != ((w + step - 1) // step) * ((h + step - 1) // step):
        raise ValueError(f"Invalid tile count in {source}")
    return Image.new("RGB", (w, h)), payload


def _groups(paths, encode):
    # Limit live RGB storage even when traversing a very large input tree.
    batch = []
    pixels = 0
    for src, dst in paths:
        image, payload = _load(src, encode)
        batch.append((image, payload, dst))
        pixels += image.width * image.height
        if len(batch) == 16 or pixels >= 24_000_000:
            yield batch
            batch = []
            pixels = 0
    if batch:
        yield batch


def _input(image, box, pad):
    tile = to_tensor(image.crop(box)).unsqueeze(0)
    if any(pad):
        tile = F.pad(tile, pad, mode="replicate")
    return tile.pin_memory()


def _process(batch, encode, sessions, model, fused):
    by_size = defaultdict(list)
    for image, payload, _ in batch:
        for i, (size, box, pad) in enumerate(_regions(*image.size, payload["step"])):
            by_size[size].append((image, payload["tiles"], i, box, pad))

    for size, tasks in by_size.items():
        if size not in sessions:
            sessions[size] = TileCodec(model, size=size, fused=fused)
        codec = sessions[size]
        if encode:
            inputs = (_input(img, box, pad) for img, _, _, box, pad in tasks)
            for (_, tiles, i, _, _), item in zip(tasks, codec.compress_many(inputs), strict=True):
                tiles[i] = (item["strings"], item["shape"])
        else:
            inputs = (dict(strings=tiles[i][0], shape=tiles[i][1]) for _, tiles, i, _, _ in tasks)
            for (img, _, _, box, pad), out in zip(tasks, codec.decompress_many(inputs), strict=True):
                x, y, right, bottom = box
                left, _, top, _ = pad
                crop = out[0, :, top:top+bottom-y, left:left+right-x]
                rgb = crop.permute(1, 2, 0).mul(255).round_().byte().contiguous()
                img.paste(Image.fromarray(rgb.cpu().numpy()), (x, y))


def _save(image, payload, dst, encode):
    try:
        if encode:
            _publish(dst, lambda f: pickle.dump(payload, f))
        else:
            _publish(dst, lambda f: image.save(f, format="PNG", compress_level=1))
        return dst
    finally:
        image.close()


def _files(source, dest, encode, overwrite):
    kinds = {".png", ".jpg", ".jpeg", ".webp"} if encode else {".tcm"}
    for root, dirs, names in os.walk(source):
        dirs[:] = sorted(name for name in dirs if (Path(root) / name).resolve() != dest)
        for name in sorted(names):
            src = Path(root) / name
            if src.suffix.lower() not in kinds:
                continue
            dst = dest / src.relative_to(source)
            dst = dst.with_name(dst.name + (".tcm" if encode else ".png"))
            if overwrite or not dst.exists():
                yield src, dst


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("encode", "decode"))
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-fusion", action="store_true", help="Use ordinary transforms inside graphs")
    args = parser.parse_args()
    src, dst = args.source.resolve(), args.dest.resolve()
    if not src.is_dir() or src == dst:
        parser.error("Choose an existing input directory and a separate output directory")
    torch.set_num_threads(4)
    model = TCM().cuda().eval()
    model.load_checkpoint(args.checkpoint)
    model.update(force=True)
    model.enable_mixed_transforms(torch.float16)
    encode = args.mode == "encode"
    sessions = {}
    paths = _files(src, dst, encode, args.overwrite)
    start = time.perf_counter()
    files = pixels = tiles = 0
    # PNG encoding can take longer than copying reconstructed pixels back
    # to the host. Keep a bounded write queue while the GPU works ahead.
    writes = deque()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for group in _groups(paths, encode):
            _process(group, encode, sessions, model, not args.no_fusion)
            files += len(group)
            for image, payload, target in group:
                if len(writes) == 3:
                    print(writes.popleft().result(), flush=True)
                writes.append(pool.submit(_save, image, payload, target, encode))
                pixels += payload["w"] * payload["h"]
                tiles += len(payload["tiles"])
        while writes:
            print(writes.popleft().result(), flush=True)
    elapsed = time.perf_counter() - start
    print(f"{files} files, {tiles} tiles, {elapsed:.3f} s, {pixels/1e6/elapsed:.2f} MP/s")


if __name__ == "__main__":
    main()
