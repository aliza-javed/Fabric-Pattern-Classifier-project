# Your dataset goes here

Make one folder per pattern and put your photos inside:

```
data/
├── plain/          photo1.jpg, photo2.jpg, ...
├── striped/
├── checked/
├── floral/
└── embroidered/
```

The folder names become the class names, so you can add or rename classes
(for example `block_print` or `paisley`) just by adding a folder.

## How many photos?

| Photos per class | What to expect |
|---|---|
| 20 | Enough to see it working |
| 50 | A good first model |
| 100+ | Try `--fine-tune` for better accuracy |

Try to keep the classes roughly the same size.

## Tips for taking photos

- **Use your own photos**: your wardrobe, family's clothes, fabric shops (ask first).
- Fill the frame with fabric; avoid hands, hangers and background.
- Take photos in different light, from different distances and angles.
- Prefer **many different fabrics** over many photos of the same one. Ten
  photos of one striped shirt teach the model that shirt, not "striped".
- Be careful with labels: a mislabelled photo teaches the model the wrong thing.

The photos themselves are not uploaded to GitHub (see `.gitignore`), only this guide.
