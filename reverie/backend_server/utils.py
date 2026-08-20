"""
utils.py — local environment config, normally gitignored (holds API keys)
and populated per-checkout from a utils.py.example / README instructions.

This checkout didn't include one, which breaks every module that does
`from utils import *` (reverie.py, maze.py, gpt_structure.py, ...). Recreated
here with the standard generative-agents field set and no real key, so those
imports succeed; set OPENAI_API_KEY in the environment (or edit this file)
to enable actual OpenAI calls.
"""
import os

# Reads OPENAI_API_KEY from the environment rather than hardcoding a secret.
openai_api_key = os.getenv("OPENAI_API_KEY", "")
key_owner = os.getenv("KEY_OWNER", "")

maze_assets_loc = "../../environment/frontend_server/static_dirs/assets"
env_matrix = f"{maze_assets_loc}/the_ville/matrix"
env_visuals = f"{maze_assets_loc}/the_ville/visuals"

fs_storage = "../../environment/frontend_server/storage"
fs_temp_storage = "../../environment/frontend_server/temp_storage"

collision_block_id = "32125"

debug = True
