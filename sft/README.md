# Reproducing the original Text-Before-Vision SFT

The files in this directory preserve the upstream LLaMA-Factory SFT settings while making paths explicit for this machine. The two JSON files and GeoLLaVA images remain under `/root/wfx/datasets/initiacms`. The `media_dir` argument in the launch script resolves the original `GeoLLaVA-Data/...` image references without rewriting the source annotations.
