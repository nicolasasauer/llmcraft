#!/usr/bin/env python3
"""Erneuert die Referenzdaten der Tests mit llama.cpp und gguf-py.

Braucht: pip install llama-cpp-python gguf numpy

1) Testmodelle schreiben:
   LLMC_DUMP_MODELS=/tmp/llmc-golden cargo test -p llmc-infer --test dump_models -- --ignored
2) Referenz-Logits rechnen (legt tests/data/logits-*.bin an):
   python3 make_reference.py logits /tmp/llmc-golden
3) Nur bei neuen Quantisierungstypen: quantisierte Beispielzeilen samt exakt
   entpackten Werten sammeln (legt tests/data/quant-golden.gguf an). MODELL-*.gguf
   sind beliebige mit llama.cpp quantisierte Dateien mit 256 Werten breiten Tensoren:
   python3 make_reference.py quants MODELL-Q4_0.gguf MODELL-Q4_K_M.gguf ...
"""
import os
import sys

import numpy as np

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
VARIANTS = ["llama", "qwen2", "qwen3", "phi3", "phi3-swa", "gemma", "gemma2", "gemma3"]


def logits(src):
    import llama_cpp

    llama_cpp.llama_backend_init()
    tokens = [int(t) for t in open(os.path.join(src, "tokens.txt")).read().split()]
    for v in VARIANTS:
        llm = llama_cpp.Llama(os.path.join(src, v + ".gguf"), n_ctx=128, n_batch=128, logits_all=True, verbose=False, n_threads=1)
        llm.eval(tokens)
        ref = np.array(llm.scores[: len(tokens)], dtype="<f4")
        ref.tofile(os.path.join(DATA, f"logits-{v}.bin"))
        print(f"{v}: {ref.shape}, Streuung {ref.std():.3f}")
        del llm


def quants(files):
    import gguf

    rows, cols = 2, 256
    out = gguf.GGUFWriter(os.path.join(DATA, "quant-golden.gguf"), "llama")
    seen = set()
    for path in files:
        for t in gguf.GGUFReader(path).tensors:
            name = t.tensor_type.name
            shape = [int(d) for d in t.shape]
            if name in seen or name == "F32" or len(shape) != 2 or shape[0] != cols or shape[1] < rows:
                continue
            seen.add(name)
            raw = np.array(t.data).reshape(shape[1], -1)[:rows]
            exact = gguf.quants.dequantize(raw, t.tensor_type).astype("<f4").reshape(rows, cols)
            out.add_tensor(f"w.{name}", np.ascontiguousarray(raw), raw_dtype=t.tensor_type)
            out.add_tensor(f"ref.{name}", exact)
            print(f"{name}: aus {os.path.basename(path)}:{t.name}")
    out.write_header_to_file()
    out.write_kv_data_to_file()
    out.write_tensors_to_file()
    out.close()


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "logits":
        logits(sys.argv[2])
    elif len(sys.argv) >= 3 and sys.argv[1] == "quants":
        quants(sys.argv[2:])
    else:
        sys.exit(__doc__)
