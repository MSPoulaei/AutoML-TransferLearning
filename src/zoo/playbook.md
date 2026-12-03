# Backbone selection playbook (expert tips, v1)

Written on 2026-12-03, before any zoo probe result existed. It is general advice from the
transfer-learning literature, not from our results. Do not edit it after seeing results; add a
new version instead. (The only zoo results seen before writing it were two EuroSAT numbers for
general models: ResNet-50 0.886 and EfficientNet-B3 0.873.)

1. **Domain gap decides.** The further the images are from everyday web photos (medical
   scans, microscopy, satellite or aerial views), the more a backbone pretrained on that domain
   tends to help. For ordinary photos, large general models are hard to beat.
2. **Domain specialists can be narrow.** A specialist helps when its pretraining data matches
   the target closely. A biomedical model trained on paper figures may not match a specific
   imaging modality, and a biology model trained on organisms covers wild species better
   than pets or domestic breeds.
3. **Web-nameable fine-grained classes favour image-text models.** Classes that people name and
   describe online (car models, aircraft types, products, species) suit CLIP-style models trained
   on image-text pairs.
4. **Self-supervised DINOv2 features are a strong default for frozen use.** They work well with a
   linear classifier on top, especially for fine-grained shapes, textures and natural images.
5. **Larger pretraining usually gives better frozen features.** ImageNet-21k or 22k models beat
   ImageNet-1k models of the same size, and web-scale models (CLIP, SigLIP, DINOv2) usually beat both.
6. **Bigger models help less when labels are very few.** With a handful of images per class,
   feature quality matters more than size. A small strong model can match a larger one.
7. **Low-resolution images** (for example 32 to 64 px, upsampled) blunt the advantage of models
   pretrained on high-resolution detail.
8. **With frozen features and few labels, avoid relying on fine-tuning** to fix a poor domain
   match. Pick the backbone whose features already separate the classes.
