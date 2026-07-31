"""
Confirms every module that's supposed to source its constants from
config.yaml actually does — catches the mistake of adding a new
tunable constant somewhere and forgetting to wire it through config.py.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CONFIG


class TestConfigWiring:
    def test_chunker_sources_min_chunk_words_from_config(self):
        import chunker
        assert chunker.MIN_CHUNK_WORDS == CONFIG["chunking"]["min_chunk_words"]

    def test_rerank_sources_threshold_and_k_bounds_from_config(self):
        import rerank
        assert rerank.RERANK_THRESHOLD == CONFIG["rerank"]["threshold"]
        assert rerank.MIN_K == CONFIG["rerank"]["min_k"]
        assert rerank.MAX_K == CONFIG["rerank"]["max_k"]
        assert rerank.RERANK_MODEL_NAME == CONFIG["rerank"]["model_name"]

    def test_query_sources_retrieval_and_generation_settings_from_config(self):
        import query
        assert query.EMBEDDING_MODEL_NAME == CONFIG["embedding"]["model_name"]
        assert query.CANDIDATE_K == CONFIG["retrieval"]["candidate_k"]
        assert query.DEFAULT_TOP_K == CONFIG["retrieval"]["default_top_k"]
        assert query.GENERATION_MODEL == CONFIG["generation"]["model_name"]
        assert query.COLLECTION_NAME == CONFIG["index"]["collection_name"]

    def test_build_index_sources_index_settings_from_config(self):
        import build_index
        assert build_index.COLLECTION_NAME == CONFIG["index"]["collection_name"]
        assert build_index.BATCH_SIZE == CONFIG["index"]["batch_size"]
        assert build_index.EMBEDDING_MODEL_NAME == CONFIG["embedding"]["model_name"]

    def test_chat_sources_history_length_from_config(self):
        import chat
        assert chat.MAX_HISTORY_TURNS == CONFIG["chat"]["max_history_turns"]

    def test_changing_config_value_actually_changes_behavior(self):
        """Not just 'does the constant match config' but 'does editing
        config.yaml actually change what the code does' — load a custom
        config and confirm chunk_text() respects a different target_words."""
        import tempfile
        from chunker import chunk_text

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("chunking:\n  target_words: 20\n  overlap_words: 5\n  min_chunk_words: 5\n")
            custom_path = f.name
        try:
            from config import load_config
            custom_config = load_config(custom_path)
            assert custom_config["chunking"]["target_words"] == 20

            long_text = "word " * 100
            chunks_small = chunk_text(long_text, "f.txt",
                                       target_words=custom_config["chunking"]["target_words"],
                                       overlap_words=custom_config["chunking"]["overlap_words"])
            chunks_default = chunk_text(long_text, "f.txt")
            assert len(chunks_small) > len(chunks_default), \
                "a smaller target_words should produce MORE, smaller chunks"
        finally:
            os.remove(custom_path)
