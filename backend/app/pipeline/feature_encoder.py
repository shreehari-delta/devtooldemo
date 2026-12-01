"""Tokenizer management (StarCoder2-3B preferred, BPE training-only fallback) and PyG Data encoding."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from torch_geometric.data import Data

from backend.app.config import settings
from backend.app.core.exceptions import CausalGateError, ErrorCode
from backend.app.core.integrity import record_artifact_in_manifest
from backend.app.core.security import atomic_write_json
from backend.app.pipeline.graph_builder import EDGE_TYPES, NODE_TYPES, CodeGraph

SEC_FEAT_DIM = 24
POS_ENC_DIM = 16
EDGE_ATTR_DIM = 16


def sinusoidal_encoding(positions: np.ndarray, dim: int = POS_ENC_DIM) -> np.ndarray:
    """Compute sinusoidal positional encoding for a 1D array of positions [N]."""
    n = positions.shape[0]
    pe = np.zeros((n, dim), dtype=np.float32)
    if n == 0:
        return pe
    pos = positions.astype(np.float32)[:, None]
    div_term = np.exp(
        np.arange(0, dim, 2, dtype=np.float32) * (-math.log(10000.0) / max(1, dim))
    )
    pe[:, 0::2] = np.sin(pos * div_term[: (dim + 1) // 2])
    if dim > 1:
        pe[:, 1::2] = np.cos(pos * div_term[: dim // 2])
    return pe


class CodeTokenizer:
    """Wrapper over StarCoder2 tokenizer (preferred) or locally-trained BPE tokenizer (fallback)."""

    def __init__(
        self,
        backend_tokenizer: Any,
        *,
        source_name: str,
        vocab_size: int,
        pad_id: int = 0,
        unk_id: int = 1,
        is_hf_transformers: bool = False,
    ) -> None:
        self._tok = backend_tokenizer
        self.source_name = source_name
        self.vocab_size = int(vocab_size)
        self.pad_id = int(pad_id)
        self.unk_id = int(unk_id)
        self.is_hf_transformers = is_hf_transformers

    def encode_fixed(self, text: str, max_len: int) -> Tuple[List[int], List[bool]]:
        """Encode text into fixed-length padded/truncated token IDs and attention mask."""
        safe_text = text if text else "<unk>"
        if self.is_hf_transformers:
            ids = self._tok.encode(
                safe_text,
                add_special_tokens=False,
                truncation=True,
                max_length=max_len,
            )
        else:
            enc = self._tok.encode(safe_text)
            ids = list(enc.ids[:max_len])

        # Clamp out-of-range IDs safely
        ids = [int(i) if 0 <= int(i) < self.vocab_size else self.unk_id for i in ids]
        mask = [True] * len(ids)
        while len(ids) < max_len:
            ids.append(self.pad_id)
            mask.append(False)
        return ids, mask

    def save(self, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        config = {
            "source_name": self.source_name,
            "vocab_size": self.vocab_size,
            "pad_id": self.pad_id,
            "unk_id": self.unk_id,
            "is_hf_transformers": self.is_hf_transformers,
        }
        if self.is_hf_transformers:
            self._tok.save_pretrained(str(out_dir))
            atomic_write_json(out_dir / "causalgate_tokenizer_meta.json", config)
            target = out_dir / "tokenizer.json"
            if not target.exists():
                target = out_dir / "causalgate_tokenizer_meta.json"
        else:
            tok_file = out_dir / "tokenizer.json"
            self._tok.save(str(tok_file))
            atomic_write_json(out_dir / "causalgate_tokenizer_meta.json", config)
            target = tok_file

        record_artifact_in_manifest(
            "tokenizer",
            target,
            kind="tokenizer",
            metadata=config,
        )
        return target

    @classmethod
    def load_or_create(
        cls,
        tokenizer_dir: Optional[Path] = None,
        *,
        allow_hf_download: bool = False,
        train_corpus: Optional[Iterable[str]] = None,
        vocab_size: Optional[int] = None,
    ) -> "CodeTokenizer":
        tdir = tokenizer_dir or (settings.weights_dir / "tokenizer")
        meta_path = tdir / "causalgate_tokenizer_meta.json"
        tok_json = tdir / "tokenizer.json"

        # 1. Load persisted local tokenizer
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("is_hf_transformers"):
                from transformers import AutoTokenizer

                hf_tok = AutoTokenizer.from_pretrained(str(tdir), local_files_only=True)
                return cls(
                    hf_tok,
                    source_name=meta.get("source_name", settings.tokenizer_name),
                    vocab_size=int(meta["vocab_size"]),
                    pad_id=int(meta.get("pad_id", 0)),
                    unk_id=int(meta.get("unk_id", 0)),
                    is_hf_transformers=True,
                )
            if tok_json.exists():
                bpe = Tokenizer.from_file(str(tok_json))
                return cls(
                    bpe,
                    source_name=meta.get("source_name", "bpe_train_only"),
                    vocab_size=int(meta["vocab_size"]),
                    pad_id=int(meta.get("pad_id", 0)),
                    unk_id=int(meta.get("unk_id", 1)),
                    is_hf_transformers=False,
                )

        # 2. Try bigcode/starcoder2-3b tokenizer (tokenizer only, never the LLM)
        if allow_hf_download:
            try:
                from transformers import AutoTokenizer

                hf_tok = AutoTokenizer.from_pretrained(settings.tokenizer_name)
                pad_id = hf_tok.pad_token_id if hf_tok.pad_token_id is not None else 0
                unk_id = hf_tok.unk_token_id if hf_tok.unk_token_id is not None else 0
                inst = cls(
                    hf_tok,
                    source_name=settings.tokenizer_name,
                    vocab_size=len(hf_tok),
                    pad_id=pad_id,
                    unk_id=unk_id,
                    is_hf_transformers=True,
                )
                inst.save(tdir)
                return inst
            except Exception:
                # Fall through cleanly to training-only BPE fallback
                pass

        # 3. Fallback: BPE trained strictly on provided training corpus
        corpus_list = list(train_corpus) if train_corpus is not None else []
        if not corpus_list:
            # Minimal bootstrap vocabulary from C/C++ keywords when no corpus yet (used in unit tests)
            corpus_list = [
                "int main ( int argc , char * argv [ ] ) { return 0 ; }",
                "void * malloc ( size_t size ) ; void free ( void * ptr ) ;",
                "char buf [ 64 ] ; strcpy ( buf , src ) ; memcpy ( dst , src , n ) ;",
                "if ( ptr == NULL ) { return -1 ; } for ( int i = 0 ; i < n ; i ++ ) { }",
                "while ( n > 0 ) { n -- ; } switch ( x ) { case 0 : break ; default : break ; }",
                "printf ( \"%s\" , str ) ; sprintf ( buf , \"%d\" , val ) ; sizeof ( int )",
            ]
        target_vocab = int(vocab_size or settings.vocab_size)
        bpe = Tokenizer(models.BPE(unk_token="<unk>"))
        bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        bpe.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=target_vocab,
            min_frequency=1,
            special_tokens=["<pad>", "<unk>", "<s>", "</s>"],
        )
        bpe.train_from_iterator(corpus_list, trainer=trainer)
        actual_vocab = max(bpe.get_vocab_size(), 4)
        pad_id = bpe.token_to_id("<pad>") or 0
        unk_id = bpe.token_to_id("<unk>") or 1
        inst = cls(
            bpe,
            source_name="bpe_train_only_fallback",
            vocab_size=actual_vocab,
            pad_id=pad_id,
            unk_id=unk_id,
            is_hf_transformers=False,
        )
        if train_corpus is not None:
            inst.save(tdir)
        return inst


class GraphFeatureEncoder:
    """Converts a CodeGraph into a validated PyTorch Geometric Data object."""

    def __init__(
        self,
        tokenizer: CodeTokenizer,
        node_token_limit: Optional[int] = None,
        edge_token_limit: Optional[int] = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.node_token_limit = int(node_token_limit or settings.node_token_limit)
        self.edge_token_limit = int(edge_token_limit or settings.edge_token_limit)

    def encode(self, graph: CodeGraph, label: Optional[int] = None) -> Data:
        n = graph.num_nodes
        if n <= 0:
            raise CausalGateError(
                ErrorCode.GRAPH_BUILD_ERROR,
                "Cannot encode empty CodeGraph with 0 nodes.",
                stage="feature_encoding",
                recoverable=False,
            )

        node_tokens = np.zeros((n, self.node_token_limit), dtype=np.int64)
        node_masks = np.zeros((n, self.node_token_limit), dtype=bool)
        node_type_ids = np.zeros((n,), dtype=np.int64)
        x_sec = np.zeros((n, SEC_FEAT_DIM), dtype=np.float32)
        ast_depths = np.zeros((n,), dtype=np.float32)

        num_node_types = len(NODE_TYPES)
        for i, node in enumerate(graph.nodes):
            ids, mask = self.tokenizer.encode_fixed(
                str(node.get("token_repr", "")), self.node_token_limit
            )
            node_tokens[i] = ids
            node_masks[i] = mask

            nt_id = int(node.get("node_type_id", num_node_types - 1))
            nt_id = max(0, min(num_node_types - 1, nt_id))
            node_type_ids[i] = nt_id

            # Security-semantic / structural features (zero lexical variable names)
            x_sec[i, nt_id] = 1.0
            x_sec[i, 16] = math.log1p(max(0, int(node.get("in_degree", 0)))) / 4.0
            x_sec[i, 17] = math.log1p(max(0, int(node.get("out_degree", 0)))) / 4.0
            ast_d = float(max(0, int(node.get("ast_depth", 0))))
            cfg_d = float(max(0, int(node.get("cfg_depth", 0))))
            x_sec[i, 18] = min(ast_d, 32.0) / 32.0
            x_sec[i, 19] = min(cfg_d, 32.0) / 32.0
            x_sec[i, 20] = math.log1p(max(0, int(node.get("dfg_in_degree", 0)))) / 4.0
            x_sec[i, 21] = math.log1p(max(0, int(node.get("dfg_out_degree", 0)))) / 4.0
            x_sec[i, 22] = float(max(0.0, min(1.0, float(node.get("kb_risk", 0.0)))))
            nt_str = node.get("node_type", "OTHER")
            x_sec[i, 23] = (
                1.0
                if nt_str in {"CALL_EXPRESSION", "POINTER_EXPRESSION", "ARRAY_ACCESS"}
                else 0.0
            )
            ast_depths[i] = ast_d

        pos_enc = sinusoidal_encoding(ast_depths, POS_ENC_DIM)

        # Edges
        m = graph.num_edges
        if m == 0:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_type_id = torch.zeros((0,), dtype=torch.long)
            edge_attr = torch.zeros((0, EDGE_ATTR_DIM), dtype=torch.float32)
            edge_tokens = torch.zeros((0, self.edge_token_limit), dtype=torch.long)
        else:
            src_list = [int(e["source"]) for e in graph.edges]
            dst_list = [int(e["target"]) for e in graph.edges]
            et_ids = [int(e.get("edge_type_id", 0)) for e in graph.edges]

            # Validate bounds
            for s, d in zip(src_list, dst_list):
                if s < 0 or s >= n or d < 0 or d >= n:
                    raise CausalGateError(
                        ErrorCode.GRAPH_BUILD_ERROR,
                        f"Invalid edge endpoint ({s} -> {d}) for num_nodes={n}",
                        stage="feature_encoding",
                        recoverable=False,
                    )

            edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
            edge_type_id = torch.tensor(et_ids, dtype=torch.long)

            edge_attr_np = np.zeros((m, EDGE_ATTR_DIM), dtype=np.float32)
            edge_tok_np = np.zeros((m, self.edge_token_limit), dtype=np.int64)
            num_etypes = len(EDGE_TYPES)
            for j, e in enumerate(graph.edges):
                et_id = max(0, min(num_etypes - 1, int(e.get("edge_type_id", 0))))
                edge_attr_np[j, et_id] = 1.0  # 0..7
                s_node = graph.nodes[e["source"]]
                d_node = graph.nodes[e["target"]]
                line_delta = float(d_node["start_line"] - s_node["start_line"])
                edge_attr_np[j, 8] = max(-1.0, min(1.0, line_delta / 20.0))
                edge_attr_np[j, 9] = 1.0 if line_delta == 0 else 0.0
                edge_attr_np[j, 10] = float(d_node.get("kb_risk", 0.0))
                edge_attr_np[j, 11] = float(s_node.get("kb_risk", 0.0))
                et_label = f"{e.get('edge_type', 'AST_CHILD')} {d_node.get('token_repr', '')}"
                e_ids, _ = self.tokenizer.encode_fixed(et_label, self.edge_token_limit)
                edge_tok_np[j] = e_ids

            edge_attr = torch.from_numpy(edge_attr_np)
            edge_tokens = torch.from_numpy(edge_tok_np)

        data = Data(
            node_tokens=torch.from_numpy(node_tokens),
            node_token_mask=torch.from_numpy(node_masks),
            node_type_id=torch.from_numpy(node_type_ids),
            x_sec=torch.from_numpy(x_sec),
            pos_enc=torch.from_numpy(pos_enc),
            edge_index=edge_index,
            edge_type_id=edge_type_id,
            edge_attr=edge_attr,
            edge_tokens=edge_tokens,
            num_nodes=n,
        )
        if label is not None:
            data.y = torch.tensor([float(label)], dtype=torch.float32)
        return data
