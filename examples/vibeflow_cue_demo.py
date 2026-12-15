"""A synthetic, model-free PixelCue measurement streamed to VibeFlow."""
from pixelcue.cues import visual_discovered
from danceflow_vibeflow.cues import flush_cues

if __name__ == "__main__":
    visual_discovered({"source": {"name": "synthetic.png", "dimensions": [32, 24]},
                       "measurements": {"colour": {"palette": [{"hex": "#236d9a"}]}}, "models": []})
    flush_cues(12)
