import os
import json
import re
import shutil
import tensorflow as tf
import numpy as np


class D804_PA_Optimization_Brain_model:
    def __init__(self, brain_train_data_path):
        self.brain_train_data_path = brain_train_data_path
        self.model_output_path = None

    def _resolve_dataset_root(self, path):
        dataset_path = os.path.abspath(path)
        base_name = os.path.basename(os.path.normpath(dataset_path)).lower()
        if base_name in {"train", "val", "test"}:
            dataset_path = os.path.dirname(dataset_path)
        return dataset_path

    def _compute_class_weights(self, train_dir, class_names):
        counts = []
        for class_name in class_names:
            class_path = os.path.join(train_dir, class_name)
            count = 0
            if os.path.isdir(class_path):
                for _, _, files in os.walk(class_path):
                    count += len(files)
            counts.append(count)

        total = sum(counts)
        num_classes = len(class_names)
        if total == 0 or num_classes == 0:
            return None

        weights = {}
        for idx, count in enumerate(counts):
            if count > 0:
                weights[idx] = total / (num_classes * count)
        return weights if weights else None

    def _write_confusion_matrix_txt(
        self,
        output_txt_path,
        class_names,
        confusion_matrix,
        metrics,
    ):
        matrix_rows = confusion_matrix.tolist()
        max_value_len = max((len(str(v)) for row in matrix_rows for v in row), default=1)
        row_label_width = max(len("true\\pred"), max((len(n) for n in class_names), default=0)) + 2
        value_col_width = max(max_value_len, max((len(n) for n in class_names), default=0)) + 2

        with open(output_txt_path, "w", encoding="utf-8") as txt_file:
            txt_file.write("Validation Metrics\n")
            for metric_name in ["loss", "accuracy", "top2_accuracy", "sparse_categorical_accuracy", "sparse_top_k_categorical_accuracy"]:
                if metric_name in metrics:
                    txt_file.write(f"{metric_name}: {float(metrics[metric_name]):.6f}\n")

            txt_file.write("\n")
            txt_file.write("Class order\n")
            txt_file.write(f"{class_names}\n\n")
            txt_file.write("Confusion matrix (rows=true, cols=pred)\n")

            header = f"{'true\\pred':<{row_label_width}}" + "".join(
                f"{name:<{value_col_width}}" for name in class_names
            )
            txt_file.write(header.rstrip() + "\n")

            for class_name, row in zip(class_names, matrix_rows):
                line = f"{class_name:<{row_label_width}}" + "".join(
                    f"{str(value):<{value_col_width}}" for value in row
                )
                txt_file.write(line.rstrip() + "\n")

    def _evaluate_split(self, data_path, model_path, output_file_name, preferred_split):
        if not os.path.isfile(model_path):
            print(f"Model file not found: {model_path}")
            return None

        try:
            model = tf.keras.models.load_model(model_path)
        except Exception as e:
            print(f"Error loading model: {e}")
            return None

        image_size = (224, 224)
        batch_size = 16

        resolved_path = os.path.abspath(data_path)
        candidate_split = os.path.join(resolved_path, preferred_split)
        if os.path.isdir(candidate_split):
            resolved_path = candidate_split

        if not os.path.isdir(resolved_path):
            print(f"Data folder not found: {resolved_path}")
            return None

        try:
            ds = tf.keras.utils.image_dataset_from_directory(
                resolved_path,
                labels="inferred",
                label_mode="int",
                image_size=image_size,
                batch_size=batch_size,
                shuffle=False,
            )
        except Exception as e:
            print(f"Error loading dataset from {resolved_path}: {e}")
            return None

        class_names = list(ds.class_names)
        if len(class_names) < 2:
            print(f"Expected class subfolders in: {resolved_path}")
            return None

        ds = ds.prefetch(tf.data.AUTOTUNE)
        metrics = model.evaluate(ds, verbose=1, return_dict=True)

        y_true_batches = []
        for _, labels in ds:
            y_true_batches.append(tf.cast(labels, tf.int32))
        y_true = tf.concat(y_true_batches, axis=0) if y_true_batches else tf.constant([], dtype=tf.int32)

        probabilities = model.predict(ds, verbose=0)
        y_pred = (
            tf.argmax(probabilities, axis=1, output_type=tf.int32)
            if len(probabilities) > 0
            else tf.constant([], dtype=tf.int32)
        )

        confusion_matrix = tf.math.confusion_matrix(
            y_true,
            y_pred,
            num_classes=len(class_names),
        ).numpy()

        print("Confusion matrix (rows=true, cols=pred):")
        print(f"Class order: {class_names}")
        print(confusion_matrix)

        output_txt_path = os.path.join(resolved_path, output_file_name)
        try:
            self._write_confusion_matrix_txt(
                output_txt_path=output_txt_path,
                class_names=class_names,
                confusion_matrix=confusion_matrix,
                metrics=metrics,
            )
            print(f"Confusion matrix TXT saved to: {output_txt_path}")
        except Exception as e:
            print(f"Could not write confusion matrix TXT: {e}")

        result = {
            "metrics": {k: float(v) for k, v in metrics.items()},
            "class_names": class_names,
            "confusion_matrix": confusion_matrix.tolist(),
            "confusion_matrix_txt_path": output_txt_path,
        }
        return result

    def generate_model(self):
        dataset_path = self._resolve_dataset_root(self.brain_train_data_path)
        train_dir = os.path.join(dataset_path, "train")
        val_dir = os.path.join(dataset_path, "val")
        test_dir = os.path.join(dataset_path, "test")

        if not all(os.path.isdir(path) for path in [train_dir, val_dir, test_dir]):
            print(f"Missing expected split folders in: {dataset_path}")
            print("Expected: train/, val/, test/")
            return None

        image_size = (224, 224)
        batch_size = 16
        initial_learning_rate = 3e-4
        fine_tune_learning_rate = 1e-5
        label_smoothing = 0.05
        initial_epochs = 12
        fine_tune_epochs = 10

        save_root = os.path.dirname(dataset_path)
        self.model_output_path = os.path.join(save_root, "brain_Optimization_model.keras")
        class_names_output_path = os.path.join(save_root, "brain_Optimization_model_classes.json")

        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            labels="inferred",
            label_mode="int",
            image_size=image_size,
            batch_size=batch_size,
            shuffle=True,
            seed=42,
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            val_dir,
            labels="inferred",
            label_mode="int",
            image_size=image_size,
            batch_size=batch_size,
            shuffle=False,
        )
        test_ds = tf.keras.utils.image_dataset_from_directory(
            test_dir,
            labels="inferred",
            label_mode="int",
            image_size=image_size,
            batch_size=batch_size,
            shuffle=False,
        )

        class_names = list(train_ds.class_names)
        num_classes = len(class_names)
        if num_classes < 2:
            print("At least two classes are required to train the model.")
            return None

        class_weight = self._compute_class_weights(train_dir, class_names)
        if class_weight is not None:
            print(f"Using class weights: {class_weight}")

        autotune = tf.data.AUTOTUNE
        train_ds = train_ds.prefetch(autotune)
        val_ds = val_ds.cache().prefetch(autotune)
        test_ds = test_ds.cache().prefetch(autotune)

        data_augmentation = tf.keras.Sequential(
            [
                tf.keras.layers.RandomFlip("horizontal"),
                tf.keras.layers.RandomRotation(0.06),
                tf.keras.layers.RandomZoom(0.1),
                tf.keras.layers.RandomContrast(0.15),
            ],
            name="augmentation",
        )

        base_model = tf.keras.applications.MobileNetV2(
            include_top=False,
            weights="imagenet",
            input_shape=(image_size[0], image_size[1], 3),
        )
        base_model.trainable = False

        inputs = tf.keras.Input(shape=(image_size[0], image_size[1], 3))
        x = data_augmentation(inputs)
        x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
        x = base_model(x, training=False)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        # Keep dropout active at inference for Monte Carlo uncertainty sampling.
        x = tf.keras.layers.Dropout(0.35, name="mc_dropout")(x, training=True)
        outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
        model = tf.keras.Model(inputs, outputs, name="brain_tumor_classifier_optimized")

        try:
            loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(
                label_smoothing=label_smoothing
            )
        except TypeError:
            print("label_smoothing is not supported by this TensorFlow/Keras build; using default sparse categorical crossentropy.")
            loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=initial_learning_rate),
            loss=loss_fn,
            metrics=[
                tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
                tf.keras.metrics.SparseTopKCategoricalAccuracy(k=2, name="top2_accuracy"),
                tf.keras.metrics.SparseCategoricalCrossentropy(name="nll"),
            ],
        )

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                patience=6,
                restore_best_weights=True,
                mode="max",
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.3,
                patience=2,
                min_lr=1e-7,
                verbose=1,
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=self.model_output_path,
                monitor="val_accuracy",
                mode="max",
                save_best_only=True,
            ),
        ]

        print("Starting optimization model training...")
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=initial_epochs,
            callbacks=callbacks,
            class_weight=class_weight,
            verbose=1,
        )

        base_model.trainable = True
        for layer in base_model.layers[:-40]:
            layer.trainable = False
        for layer in base_model.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=fine_tune_learning_rate),
            loss=loss_fn,
            metrics=[
                tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
                tf.keras.metrics.SparseTopKCategoricalAccuracy(k=2, name="top2_accuracy"),
                tf.keras.metrics.SparseCategoricalCrossentropy(name="nll"),
            ],
        )

        print("Starting optimization fine-tuning...")
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=initial_epochs + fine_tune_epochs,
            initial_epoch=initial_epochs,
            callbacks=callbacks,
            class_weight=class_weight,
            verbose=1,
        )

        test_metrics = model.evaluate(test_ds, return_dict=True, verbose=1)
        print(f"Test metrics: {test_metrics}")

        with open(class_names_output_path, "w", encoding="utf-8") as class_file:
            json.dump({"class_names": class_names}, class_file, indent=2)

        print(f"Best optimization model saved to: {self.model_output_path}")
        print(f"Optimization class mapping saved to: {class_names_output_path}")

        return model

    def predict_with_uncertainty(self, model, images, n_samples=30):
        # Monte Carlo inference: repeated stochastic forward passes.
        probs = tf.stack([model(images, training=True) for _ in range(n_samples)], axis=0)
        mean_probs = tf.reduce_mean(probs, axis=0)
        std_probs = tf.math.reduce_std(probs, axis=0)
        return mean_probs, std_probs

    def validate_images(self, validate_data_path, model_path):
        return self._evaluate_split(
            data_path=validate_data_path,
            model_path=model_path,
            output_file_name="Optimized_validation_confusion_matrix.txt",
            preferred_split="val",
        )

    def perdict_and_evaluate(self, test_data_path, model_path):
        return self._evaluate_split(
            data_path=test_data_path,
            model_path=model_path,
            output_file_name="Optimized_perdict_and_evaluate_confusion_matrix.txt",
            preferred_split="test",
        )

    def detect_and_save_probabilistic_boxes(
        self,
        test_data_path,
        model_path,
        output_base_path=None,
        n_samples=30,
    ):
    
        try:
            from PIL import Image, ImageDraw, ImageFont
        except ImportError:
            print(
                "Pillow is required for probabilistic detection visualisation. "
                "Install it with:  pip install Pillow"
            )
            return

        # Backward compatibility: if the 3rd positional argument is an int,
        # treat it as n_samples from the old function signature.
        if isinstance(output_base_path, int):
            n_samples = output_base_path
            output_base_path = None

        if not isinstance(n_samples, int) or n_samples <= 0:
            print(f"Invalid n_samples value: {n_samples}")
            return

        # Load class names
        class_names = []
        class_names_files = [
            os.path.join(os.path.dirname(model_path), "brain_Optimization_model_classes.json"),
            os.path.join(os.path.dirname(model_path), "brain_model_classes.json"),
        ]
        for class_names_file in class_names_files:
            if not os.path.isfile(class_names_file):
                continue
            try:
                with open(class_names_file, "r", encoding="utf-8") as fh:
                    payload = json.load(fh)
                    class_names = [str(n) for n in payload.get("class_names", [])]
                if class_names:
                    break
            except (json.JSONDecodeError, OSError):
                continue

        # Use input-saliency gradients for localization to avoid nested-model
        # graph disconnections that can happen with intermediary tensor taps.

        image_size = (224, 224)
        supported_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

        # Resolve test directory
        test_root = os.path.abspath(test_data_path)
        candidate = os.path.join(test_root, "test")
        if os.path.isdir(candidate):
            test_root = candidate

        if not os.path.isdir(test_root):
            print(f"Test folder not found: {test_root}")
            return

        if not class_names:
            class_names = sorted(
                e
                for e in os.listdir(test_root)
                if os.path.isdir(os.path.join(test_root, e))
            )

        # Output folder 
        output_parent = (
            os.path.abspath(output_base_path)
            if isinstance(output_base_path, str) and output_base_path.strip()
            else os.path.dirname(model_path)
        )
        output_root = os.path.join(output_parent, "Optimized_probabilistic_detections")
        summary_path = os.path.join(output_root, "detection_summary.txt")

        def _build_output_path(image_path_value):
            rel_path_value = os.path.relpath(image_path_value, os.path.dirname(test_root))
            out_path_value = os.path.join(output_root, rel_path_value)
            if os.path.splitext(out_path_value)[1].lower() in {".tif", ".tiff"}:
                out_path_value = os.path.splitext(out_path_value)[0] + ".png"
            return out_path_value

        def _parse_bbox_text(bbox_text):
            bbox_text = bbox_text.strip()
            if bbox_text == "no_ROI":
                return None
            if bbox_text.startswith("[") and bbox_text.endswith("]"):
                raw_parts = [p.strip() for p in bbox_text[1:-1].split(",")]
                if len(raw_parts) == 4 and all(p.lstrip("-").isdigit() for p in raw_parts):
                    return [int(v) for v in raw_parts]
            return None

        def _is_normal_data(image_path_value):
            rel_image = os.path.relpath(image_path_value, test_root)
            first_part = os.path.normpath(rel_image).split(os.sep)[0].lower()
            return first_part == "normal"

        # Load cached results from all prior detection folders 
        # Priority: main > _1 > _2  (first hit per image wins)
        extra_cache_roots = [
            os.path.join(output_parent, "Optimized_probabilistic_detections_1"),
            os.path.join(output_parent, "Optimized_probabilistic_detections_2"),
        ]
        cache_summary_paths = [summary_path] + [
            os.path.join(r, "detection_summary.txt") for r in extra_cache_roots
        ]

        cached_rows = {}
        cached_uncertainties = []

        def _load_summary(sp):
            if not os.path.isfile(sp):
                return
            cache_dir = os.path.dirname(sp)
            try:
                with open(sp, "r", encoding="utf-8") as sf:
                    for line in sf:
                        row = line.strip()
                        if (
                            not row
                            or row.startswith("PROBABILISTIC")
                            or row.startswith("=")
                            or row.startswith("MC samples")
                            or row.startswith("Activation threshold")
                            or row.startswith("image")
                            or row.startswith("-")
                        ):
                            continue

                        match = re.match(
                            r"^(?P<image>\S+)\s+(?P<pred>\S+)\s+"
                            r"(?P<conf>\d*\.\d+)\s+(?P<unc>\d*\.\d+)\s+(?P<bbox>.+)$",
                            row,
                        )
                        if not match:
                            continue

                        rel_image_path = match.group("image")
                        rel_image_norm = os.path.normpath(rel_image_path)
                        abs_candidate_a = os.path.normpath(
                            os.path.join(test_root, rel_image_norm)
                        )
                        abs_candidate_b = os.path.normpath(
                            os.path.join(os.path.dirname(test_root), rel_image_norm)
                        )
                        if os.path.isfile(abs_candidate_a):
                            abs_image_path = abs_candidate_a
                        elif os.path.isfile(abs_candidate_b):
                            abs_image_path = abs_candidate_b
                        elif rel_image_norm.startswith(f"test{os.sep}"):
                            abs_image_path = abs_candidate_b
                        else:
                            abs_image_path = abs_candidate_a

                        if _is_normal_data(abs_image_path):
                            continue

                        # Already populated by a higher-priority cache; skip.
                        if abs_image_path in cached_rows:
                            continue

                        # Look for the annotated image in this cache's output tree.
                        rel_from_test_parent = os.path.relpath(
                            abs_image_path, os.path.dirname(test_root)
                        )
                        cached_out = os.path.normpath(
                            os.path.join(cache_dir, rel_from_test_parent)
                        )
                        if os.path.splitext(cached_out)[1].lower() in {".tif", ".tiff"}:
                            cached_out = os.path.splitext(cached_out)[0] + ".png"

                        confidence = float(match.group("conf"))
                        uncertainty = float(match.group("unc"))
                        cached_rows[abs_image_path] = {
                            "image_path": abs_image_path,
                            "predicted_label": match.group("pred"),
                            "confidence": round(confidence, 6),
                            "uncertainty": round(uncertainty, 6),
                            "bounding_box": _parse_bbox_text(match.group("bbox")),
                            "output_path": cached_out,
                        }
                        cached_uncertainties.append(uncertainty)
            except OSError:
                pass

        for _sp in cache_summary_paths:
            _load_summary(_sp)

        uncertainty_scale = 0.15
        if cached_uncertainties:
            dynamic_scale = float(np.percentile(cached_uncertainties, 90))
            if dynamic_scale > 1e-6:
                uncertainty_scale = dynamic_scale

        # Collect image paths 
        image_paths = []
        skipped_normal_images = 0
        for dirpath, _, filenames in os.walk(test_root):
            for name in sorted(filenames):
                if os.path.splitext(name)[1].lower() not in supported_exts:
                    continue
                image_path = os.path.join(dirpath, name)
                if _is_normal_data(image_path):
                    skipped_normal_images += 1
                    continue
                image_paths.append(image_path)

        if not image_paths:
            print("No non-normal images found for probabilistic detection.")
            return

        print(f"\nProbabilistic tumor detection (MC saliency)")
        print(f"  Images       : {len(image_paths)}")
        print(f"  MC samples   : {n_samples}")
        print(f"  Output folder: {output_root}")
        print(f"  Unc. scale   : {uncertainty_scale:.4f}")
        print(f"  Skipped norm.: {skipped_normal_images}")
        if cached_rows:
            print(f"  Cached rows  : {len(cached_rows)}")

        summary_rows = []
        pending_image_paths = []

        for image_path in image_paths:
            image_path = os.path.normpath(image_path)
            out_path = _build_output_path(image_path)

            cached_row = cached_rows.get(image_path)
            if cached_row is not None:
                cached_src = cached_row["output_path"]
                # Promote annotated image from a secondary cache folder if needed.
                if not os.path.isfile(out_path) and os.path.isfile(cached_src):
                    os.makedirs(os.path.dirname(out_path), exist_ok=True)
                    shutil.copy2(cached_src, out_path)
                if os.path.isfile(out_path):
                    summary_rows.append(
                        {
                            "image_path": image_path,
                            "predicted_label": cached_row["predicted_label"],
                            "confidence": cached_row["confidence"],
                            "uncertainty": cached_row["uncertainty"],
                            "bounding_box": cached_row["bounding_box"],
                            "output_path": out_path,
                        }
                    )
                    print(
                        f"  [cached] {cached_row['predicted_label']:13s} "
                        f"conf={cached_row['confidence']:.3f} "
                        f"unc={cached_row['uncertainty']:.3f}  ->  "
                        f"{os.path.relpath(out_path, output_root)}"
                    )
                    continue

            pending_image_paths.append(image_path)

        print(f"  Pending rows : {len(pending_image_paths)}")

        if pending_image_paths and not os.path.isfile(model_path):
            print(f"Model file not found: {model_path}")
            return

        if pending_image_paths:
            try:
                model = tf.keras.models.load_model(model_path)
            except Exception as exc:
                print(f"Error loading model: {exc}")
                return

        font = ImageFont.load_default()

        for image_path in pending_image_paths:
            out_path = _build_output_path(image_path)

            # Open original with PIL for drawing
            try:
                orig_pil = Image.open(image_path).convert("RGB")
            except Exception:
                print(f"  [skip] Cannot open: {image_path}")
                continue

            orig_w, orig_h = orig_pil.size

            # Preprocess for model (resize + float; no normalisation — the model
            # has its own preprocess_input layer inside)
            raw_bytes = tf.io.read_file(image_path)
            img_tensor = tf.image.decode_image(
                raw_bytes, channels=3, expand_animations=False
            )
            img_tensor = tf.cast(tf.image.resize(img_tensor, image_size), tf.float32)
            image_batch = tf.expand_dims(img_tensor, axis=0)

            # Stage 1: MC sampling for class probabilities 
            all_probs = []
            for _ in range(n_samples):
                probs = model(image_batch, training=True)
                all_probs.append(probs.numpy()[0])

            mean_probs = np.mean(all_probs, axis=0)
            std_probs = np.std(all_probs, axis=0)
            top_class = int(np.argmax(mean_probs))
            confidence = float(mean_probs[top_class])
            uncertainty = float(std_probs[top_class])
            predicted_label = (
                class_names[top_class]
                if top_class < len(class_names)
                else f"class_{top_class}"
            )

            # Stage 2: MC saliency for probabilistic localisation
            all_heatmaps = []
            for _ in range(n_samples):
                image_var = tf.Variable(image_batch)
                with tf.GradientTape() as tape:
                    preds = model(image_var, training=True)
                    score = preds[:, top_class]
                grads = tape.gradient(score, image_var)
                if grads is None:
                    continue
                # Saliency map from absolute input gradients.
                heatmap = tf.reduce_mean(tf.abs(grads[0]), axis=-1)
                all_heatmaps.append(heatmap.numpy())

            if not all_heatmaps:
                print(f"  [warn] Saliency map failed for: {image_path}")
                continue

            # Average heatmaps across MC passes → probabilistic activation map
            mean_heatmap = np.mean(np.stack(all_heatmaps, axis=0), axis=0)
            h_max = mean_heatmap.max()
            if h_max > 0:
                mean_heatmap = mean_heatmap / h_max

            # Resize activation map to original image dimensions
            heatmap_pil = Image.fromarray(
                (mean_heatmap * 255).astype(np.uint8)
            ).resize((orig_w, orig_h), Image.BILINEAR)
            heatmap_arr = np.array(heatmap_pil) / 255.0

            # Derive bounding box from 40 % threshold
            binary = heatmap_arr >= 0.4
            rows = np.where(binary.any(axis=1))[0]
            cols = np.where(binary.any(axis=0))[0]

            draw = ImageDraw.Draw(orig_pil)

            if len(rows) > 0 and len(cols) > 0:
                y1, y2 = int(rows[0]), int(rows[-1])
                x1, x2 = int(cols[0]), int(cols[-1])

                # Box colour: green = confident (low uncertainty), red = uncertain
                norm_unc = min(uncertainty / uncertainty_scale, 1.0)
                box_color = (int(255 * norm_unc), int(255 * (1.0 - norm_unc)), 0)

                draw.rectangle([x1, y1, x2, y2], outline=box_color, width=3)

                label_text = (
                    f"{predicted_label} {confidence:.2f}+/-{uncertainty:.2f}"
                )
                text_y = max(y1 - 12, 0)
                text_w = len(label_text) * 6
                draw.rectangle(
                    [x1, text_y, x1 + text_w, text_y + 11], fill=box_color
                )
                draw.text(
                    (x1 + 1, text_y + 1),
                    label_text,
                    fill=(255, 255, 255),
                    font=font,
                )
            else:
                # No high-activation region found; annotate with text only.
                label_text = (
                    f"{predicted_label} {confidence:.2f}+/-{uncertainty:.2f} (no ROI)"
                )
                draw.text((2, 2), label_text, fill=(255, 200, 0), font=font)

            # Save annotated image, preserving folder structure
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            orig_pil.save(out_path)

            summary_rows.append(
                {
                    "image_path": image_path,
                    "predicted_label": predicted_label,
                    "confidence": round(confidence, 6),
                    "uncertainty": round(uncertainty, 6),
                    "bounding_box": (
                        [int(cols[0]), int(rows[0]), int(cols[-1]), int(rows[-1])]
                        if len(rows) > 0 and len(cols) > 0
                        else None
                    ),
                    "output_path": out_path,
                }
            )

            print(
                f"  {predicted_label:22s} "
                f"conf={confidence:.3f}  unc={uncertainty:.3f}  ->  "
                f"{os.path.relpath(out_path, output_root)}"
            )

        # Write summary text file 
        if summary_rows:
            try:
                os.makedirs(output_root, exist_ok=True)
                summary_rows = sorted(summary_rows, key=lambda row: row["image_path"])
                with open(summary_path, "w", encoding="utf-8") as sf:
                    sf.write("PROBABILISTIC GRAD-CAM DETECTION SUMMARY\n")
                    sf.write("=========================================\n")
                    sf.write(f"MC samples per image : {n_samples}\n")
                    sf.write(f"Activation threshold : 0.40\n\n")
                    sf.write(
                        f"{'image':<55} {'predicted':22} "
                        f"{'confidence':>10} {'uncertainty':>12} {'bounding_box'}\n"
                    )
                    sf.write("-" * 120 + "\n")
                    for row in summary_rows:
                        bbox_str = str(row["bounding_box"]) if row["bounding_box"] else "no_ROI"
                        rel = os.path.relpath(row["image_path"], test_root)
                        sf.write(
                            f"{rel:<55} {row['predicted_label']:22} "
                            f"{row['confidence']:>10.6f} {row['uncertainty']:>12.6f} "
                            f"{bbox_str}\n"
                        )
                print(f"\nSummary saved to: {summary_path}")
            except OSError as exc:
                print(f"Could not write detection summary: {exc}")

        print(f"\nDone. {len(summary_rows)} images saved to: {output_root}")
