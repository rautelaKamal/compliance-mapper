-- Live service, 2026-12-09 (owner decision, after the final TEST run): which embedding
-- model and which verifier prompt made each mapping. The live service can run step 6b's
-- fine-tuned model or the public base model (LIVE_EMBEDDING in .env), so a saved decision
-- must say which one proposed it.
-- Written only by compliance_mapper/decisions.py, from the proposal's embedding_model and
-- prompt_version (MappingProposal). Applied once by compliance_mapper/db.py.
--
-- Each column is a copy of the same field in the proposal JSON, so plain SQL can filter
-- and count by them; the CHECKs make the database refuse a row where the two differ.
-- Rows saved before this migration keep NULL in both columns (their proposal JSON has
-- neither field, or null ones once such a row is decided): pre-6b rows, proposed by the
-- live service before step 6b went live (base BAAI/bge-m3, prompt v3), which did not
-- record them. Step 6b went live (commit 285ad72) a few hours before this migration; the
-- project's database held no mapping at all when it was applied (2026-12-09), so no
-- step-6b mapping has NULL here.

ALTER TABLE mappings
    ADD COLUMN embedding_model text,    -- 'step6-seed1' or 'BAAI/bge-m3'; NULL: pre-6b row
    ADD COLUMN prompt_version  text,    -- 'v4'; NULL: pre-6b row
    ADD CONSTRAINT mappings_embedding_model_is_the_proposals
        CHECK (embedding_model IS NOT DISTINCT FROM proposal ->> 'embedding_model'),
    ADD CONSTRAINT mappings_prompt_version_is_the_proposals
        CHECK (prompt_version IS NOT DISTINCT FROM proposal ->> 'prompt_version');
