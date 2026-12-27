"""Audio post for the Director's Cut: diegetic ambience, mix automation, master.

Call order for the assembler (all internal processing is 48 kHz float):

1. ``ambience.build_ambience_bed`` per chapter (None -> reuse neighbour's bed)
2. ``ambience.extract_clip_audio_info`` for each video shot that keeps native sound
3. ``music.ace_generator.AceStepMusicGenerator.compose_score_for_timeline``
4. ``mix.render_mix`` -> float WAV
5. ``master.master`` -> -16 LUFS / -1 dBTP WAV, then mux with the video
"""

SAMPLE_RATE = 48000
