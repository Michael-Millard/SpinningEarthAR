# Credits and Attributions

This project uses third-party assets and resources. Below is a list of acknowledgments and license details for these assets:

## 3D Models

1. **Earth 3D Model**
   - Creator: Ringo3D
   - Source: [TurboSquid](https://www.turbosquid.com/3d-models/earth-max-free/1016431)
   - License: [TurboSquid Standard License](https://blog.turbosquid.com/turbosquid-3d-model-license/#3d-model-license)
   - Notes: The TurboSquid Standard License allows use in personal, educational, and commercial projects, but redistribution or resale of the model itself is prohibited. No changes were made to the model or its texture.

2. **Spitfire 3D Model**
   - Creator: martinsifrar
   - Source: [Sketchfab](https://sketchfab.com/3d-models/spitfire-mk-ixe-4bfb316cfc65457e9bc97346b3ccf591)
   - License: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
   - Notes: Very small changes to diffuse texture (covered symbol). No changes to model geometry.

3. **Moon 3D Model**
   - Creator: Chenchanchong
   - Source: [Sketchfab](https://skfb.ly/pzJGt)
   - License: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
   - Notes: No changes were made to the model or its texture. Only format changed from .glb to .obj via Blender.

4. **Stylized Christmas Pack** (Santa, sleigh, reindeer, elf, snowman, gingerbread man, decorated tree, gifts, decorations, toy train and track)
   - Creator: WillowBoxArt
   - Source: [Sketchfab](https://sketchfab.com/3d-models/stylized-christmas-pack-ea57b1cc9a1644229d2b1aef1901ca3a), [itch.io](https://willowboxart.itch.io/stylized-christmas-asset-pack)
   - More from the creator: [itch.io](https://willowboxart.itch.io), [Fab](https://www.fab.com/sellers/WillowBoxArt), [Patreon](https://www.patreon.com/WillowBoxArt)
   - License: WillowBoxArt Christmas Pack License (the `LICENSE.txt` shipped with the pack). Free for personal and commercial use with credit to "WillowBoxArt". The Sketchfab listing is published as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
   - Notes: Christmas assets by WillowBoxArt. The pack's license does not allow redistributing the asset files, so they are **not** included in this repository. Download the free FBX pack from one of the links above and extract it to `3d_models/christmas/willowboxart/` (that folder is gitignored). No changes were made to the models or the texture.

5. **Christmas village models** (houses, chapel, pine trees, lamp post, market stall, ice rink, skaters, ice fisherman, villagers, snow globe base, fence, bench, snow)
   - Creator: Michael Millard, generated with [Blender](https://www.blender.org/) by `tools/blender/generate_village.py`
   - License: Same as this project (MIT).
   - Notes: Original models, in `3d_models/christmas/village/` with the shared texture `textures/christmas/village_palette.png`. The single-texture gradient-atlas approach follows the convention used by the WillowBoxArt pack so the two sets sit together; no WillowBoxArt geometry or texture data is used.

## Hand Detection Dataset

6. **Hand Detection Dataset**
   - Creator: Nouman Ahsan
   - Source: [Kaggle](https://www.kaggle.com/datasets/nomihsa965/hand-detection-dataset-vocyolo-format?resource=download)
   - License: [Creative Commons Attribution-NonCommercial-ShareAlike 3.0 IGO](https://creativecommons.org/licenses/by-nc-sa/3.0/igo/)
   - Notes: No changes were made to the model or its texture.

## Machine Learning Models

7. **YOLOv11 Nano and Small Models**
   - Creator: Ultralytics
   - Source: [Ultralytics](https://ultralytics.com/)
   - License: [AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html) and Enterprise licenses.
   - Citation:
     ```
     @software{yolo11_ultralytics,
       author = {Glenn Jocher and Jing Qiu},
       title = {Ultralytics YOLO11},
       version = {11.0.0},
       year = {2024},
       url = {https://github.com/ultralytics/ultralytics},
       orcid = {0000-0001-5950-6979, 0000-0003-3783-7069},
       license = {AGPL-3.0}
     }
     ```
   - Notes: If you use YOLO11 in your work, please cite it using the format above.

---

If you use this project, please ensure compliance with the licenses of the third-party assets listed above.
