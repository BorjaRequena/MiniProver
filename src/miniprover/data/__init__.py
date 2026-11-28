"""Data layer: turns task text into what each training phase consumes.

documents   which text each phase sees (pre-train, mid-train, SFT)
chat        the chat template and SFT loss masks
build       pre-generated uint8 token shards on disk
"""
