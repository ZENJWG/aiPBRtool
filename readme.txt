pbrtools - created by Zeneric

AI-assisted PBR texture generation for:
GTA III / Proper Shaders (PBR):
https://libertycity.net/files/gta-3/249666-gta3-xbox-version-hd-ps-pbr.html
Crimson Skies / Red Skies (PBR):
https://github.com/ZENJWG/Red-Skies

Run setup.bat to download ComfyUI Portable and required models.
Windows / NVIDIA CUDA; no running ComfyUI server required.

Generate: pbr_batch.bat "input" "output" [options]
Red Skies: add --redskies --bc7
Default RGBA: normal X, normal Y (OpenGL), roughness, metallic.
Change channel order: repack_channels.bat "input" "output" --rgba normal_x,normal_y_inv,metallic,roughness

See README.md for quick start and docs/channel-packing.md for custom maps.
Run pbr_batch.bat --help for all generation options.
