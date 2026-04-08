import os
import json
import tensorflow as tf
import numpy as np




class D804_PA_Brain_model:

    def __init__(self, brain_train_data_path):
        self.brain_train_data_path = brain_train_data_path

    def _resolve_dataset_root(self):
        dataset_path = os.path.abspath(self.brain_train_data_path)
        base_name = os.path.basename(os.path.normpath(dataset_path)).lower()
        if base_name in {"train", "val", "test"}:
            dataset_path = os.path.dirname(dataset_path)
        return dataset_path

    def _compute_class_weights(self, train_dir, class_names):
        class_counts = []
        for class_name in class_names:
            class_path = os.path.join(train_dir, class_name)
            count = 0
            if os.path.isdir(class_path):
                for _, _, files in os.walk(class_path):
                    count += len(files)
            class_counts.append(count)

        total_samples = sum(class_counts)
        num_classes = len(class_names)
        if total_samples == 0 or num_classes == 0:
            return None

        class_weight = {}
        for idx, count in enumerate(class_counts):
            if count <= 0:
                continue
            class_weight[idx] = total_samples / (num_classes * count)

        return class_weight if class_weight else None

    def generate_model(self):
        dataset_path = self._resolve_dataset_root()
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
        model_output_path = os.path.join(os.path.dirname(dataset_path), "brain_model.keras")
        class_names_output_path = os.path.join(os.path.dirname(dataset_path), "brain_model_classes.json")

        print(f"Generating brain model using data from: {dataset_path}")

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

        class_names = train_ds.class_names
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
        x = tf.keras.layers.Dropout(0.3, name="mc_dropout")(x, training=True)
        outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
        model = tf.keras.Model(inputs, outputs, name="brain_tumor_classifier")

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
                patience=5,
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
                filepath=model_output_path,
                monitor="val_accuracy",
                mode="max",
                save_best_only=True,
            ),
        ]

        print("Starting initial brain model training...")
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=initial_epochs,
            callbacks=callbacks,
            class_weight=class_weight,
            verbose=1,
        )

        # Fine-tune the top layers of the pretrained backbone at a lower learning rate.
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

        print("Starting fine-tuning phase...")
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=initial_epochs + fine_tune_epochs,
            initial_epoch=initial_epochs,
            callbacks=callbacks,
            class_weight=class_weight,
            verbose=1,
        )

        test_metrics = model.evaluate(test_ds, verbose=1, return_dict=True)
        print(f"Test loss: {float(test_metrics.get('loss', 0.0)):.4f}")
        print(f"Test accuracy: {float(test_metrics.get('accuracy', 0.0)):.4f}")
        print(f"Test top-2 accuracy: {float(test_metrics.get('top2_accuracy', 0.0)):.4f}")
        if "nll" in test_metrics:
            print(f"Test NLL: {float(test_metrics['nll']):.4f}")

        with open(class_names_output_path, "w", encoding="utf-8") as class_file:
            json.dump({"class_names": class_names}, class_file, indent=2)

        print(f"Best model saved to: {model_output_path}")
        print(f"Class mapping saved to: {class_names_output_path}")

        return model    
    
    def validate_images(self, validate_data_path, model_path):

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

        resolved_validate_path = os.path.abspath(validate_data_path)
        candidate_val_dir = os.path.join(resolved_validate_path, "val")
        if os.path.isdir(candidate_val_dir):
            resolved_validate_path = candidate_val_dir

        if not os.path.isdir(resolved_validate_path):
            print(f"Validation folder not found: {resolved_validate_path}")
            return None

        try:
            validate_ds = tf.keras.utils.image_dataset_from_directory(
                resolved_validate_path,
                labels="inferred",
                label_mode="int",
                image_size=image_size,
                batch_size=batch_size,
                shuffle=False,
            )
        except Exception as e:
            print(f"Error loading validation data: {e}")
            return None

        class_names = list(validate_ds.class_names)

        if len(class_names) < 2:
            print(f"Validation data must contain class subfolders: {resolved_validate_path}")
            return None

        autotune = tf.data.AUTOTUNE
        validate_ds = validate_ds.prefetch(autotune)

        metrics = model.evaluate(validate_ds, verbose=1, return_dict=True)
        loss = float(metrics.get("loss", 0.0))

        accuracy = None
        for metric_name in ["accuracy", "sparse_categorical_accuracy"]:
            if metric_name in metrics:
                accuracy = float(metrics[metric_name])
                break

        top2_accuracy = None
        for metric_name in ["top2_accuracy", "sparse_top_k_categorical_accuracy"]:
            if metric_name in metrics:
                top2_accuracy = float(metrics[metric_name])
                break

        y_true_batches = []
        for _, labels in validate_ds:
            y_true_batches.append(tf.cast(labels, tf.int32))
        y_true = tf.concat(y_true_batches, axis=0) if y_true_batches else tf.constant([], dtype=tf.int32)

        probabilities = model.predict(validate_ds, verbose=0)
        y_pred = (
            tf.argmax(probabilities, axis=1, output_type=tf.int32)
            if len(probabilities) > 0
            else tf.constant([], dtype=tf.int32)
        )

        num_classes = len(class_names)
        confusion_matrix = tf.math.confusion_matrix(
            y_true,
            y_pred,
            num_classes=num_classes,
        ).numpy()

        print(f"Validation loss: {loss:.4f}")
        if accuracy is not None:
            print(f"Validation accuracy: {accuracy:.4f}")
        if top2_accuracy is not None:
            print(f"Validation top-2 accuracy: {top2_accuracy:.4f}")
        print("Confusion matrix (rows=true, cols=pred):")
        print(f"Class order: {class_names}")
        print(confusion_matrix)

        output_txt_path = os.path.join(resolved_validate_path, "validation_confusion_matrix.txt")
        try:
            with open(output_txt_path, "w", encoding="utf-8") as output_file:
                output_file.write("Validation Metrics\n")
                output_file.write(f"loss: {loss:.6f}\n")
                if accuracy is not None:
                    output_file.write(f"accuracy: {accuracy:.6f}\n")
                if top2_accuracy is not None:
                    output_file.write(f"top2_accuracy: {top2_accuracy:.6f}\n")
                output_file.write("\n")
                output_file.write("Class order\n")
                output_file.write(f"{class_names}\n\n")
                output_file.write("Confusion matrix (rows=true, cols=pred)\n")
                matrix_rows = confusion_matrix.tolist()
                max_value_len = max((len(str(value)) for row in matrix_rows for value in row), default=1)
                row_label_width = max(len("true\\pred"), max((len(name) for name in class_names), default=0)) + 2
                value_col_width = max(max_value_len, max((len(name) for name in class_names), default=0)) + 2

                header = f"{'true\\pred':<{row_label_width}}" + "".join(
                    f"{name:<{value_col_width}}" for name in class_names
                )
                output_file.write(header.rstrip() + "\n")

                for class_name, row in zip(class_names, matrix_rows):
                    line = f"{class_name:<{row_label_width}}" + "".join(
                        f"{str(value):<{value_col_width}}" for value in row
                    )
                    output_file.write(line.rstrip() + "\n")
            print(f"Validation confusion matrix saved to: {output_txt_path}")
        except Exception as e:
            print(f"Could not write confusion matrix txt file: {e}")

        result = {
            "loss": loss,
            "class_names": class_names,
            "confusion_matrix": confusion_matrix.tolist(),
            "confusion_matrix_txt_path": output_txt_path,
        }
        if accuracy is not None:
            result["accuracy"] = accuracy
        if top2_accuracy is not None:
            result["top2_accuracy"] = top2_accuracy

        return result
    
    def perdict_and_evaluate(self, img_folder, model):
        if not os.path.isdir(img_folder):
            print(f"Image folder does not exist: {img_folder}")
            return []

        decision_threshold = float(getattr(self, "decision_threshold", 0.99))
        class_names = []

        # Allow either a loaded model object or a path to a saved model.
        if isinstance(model, str):
            if not os.path.isfile(model):
                print(f"Model file does not exist: {model}")
                return []

            class_names_file = os.path.join(os.path.dirname(model), "brain_model_classes.json")
            if os.path.isfile(class_names_file):
                try:
                    with open(class_names_file, "r", encoding="utf-8") as class_file:
                        payload = json.load(class_file)
                        loaded_class_names = payload.get("class_names", [])
                        if isinstance(loaded_class_names, list):
                            class_names = [str(name) for name in loaded_class_names]
                except (json.JSONDecodeError, OSError):
                    pass

            model = tf.keras.models.load_model(model, compile=False)

        image_size = (224, 224)
        supported_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        image_paths = []

        if not class_names:
            class_names = sorted(
                [
                    entry
                    for entry in os.listdir(img_folder)
                    if os.path.isdir(os.path.join(img_folder, entry))
                ]
            )

        for dirpath, _, filenames in os.walk(img_folder):
            for name in filenames:
                if os.path.splitext(name)[1].lower() in supported_exts:
                    image_paths.append(os.path.join(dirpath, name))

        if not image_paths:
            print("No supported images found for evaluation.")
            return []

        class_name_to_idx = {name.lower(): idx for idx, name in enumerate(class_names)}

        results = []
        y_true = []
        y_pred = []

        for image_path in sorted(image_paths):
            image_bytes = tf.io.read_file(image_path)
            image = tf.image.decode_image(image_bytes, channels=3, expand_animations=False)
            image = tf.image.resize(image, image_size)
            image = tf.cast(image, tf.float32)
            image = tf.expand_dims(image, axis=0)

            prediction = tf.convert_to_tensor(model.predict(image, verbose=0)[0])
            if int(tf.size(prediction)) == 1:
                score = float(prediction[0])
                if len(class_names) >= 2:
                    predicted_idx = 1 if score > decision_threshold else 0
                    predicted_label = class_names[predicted_idx]
                else:
                    predicted_idx = 0
                    predicted_label = "class_0"
            else:
                predicted_idx = int(tf.argmax(prediction).numpy())
                score = float(tf.reduce_max(prediction).numpy())
                if not class_names:
                    class_names = [f"class_{idx}" for idx in range(int(tf.size(prediction)))]
                    class_name_to_idx = {name.lower(): idx for idx, name in enumerate(class_names)}
                predicted_label = (
                    class_names[predicted_idx]
                    if 0 <= predicted_idx < len(class_names)
                    else f"class_{predicted_idx}"
                )

            actual_label = os.path.basename(os.path.dirname(image_path))
            actual_idx = class_name_to_idx.get(actual_label.lower())
            predicted_idx_for_cm = class_name_to_idx.get(predicted_label.lower())

            if actual_idx is not None and predicted_idx_for_cm is not None:
                y_true.append(actual_idx)
                y_pred.append(predicted_idx_for_cm)

            print(f"{image_path} -> {predicted_label} ({score:.6f})")
            results.append(
                {
                    "image_path": image_path,
                    "actual_label": actual_label if actual_idx is not None else "UNKNOWN",
                    "predicted_label": predicted_label,
                    "prediction_score": score,
                }
            )

        if not class_names:
            print("Could not infer class names for confusion matrix.")
            return results

        if not y_true:
            print("Could not build confusion matrix because no images matched known class folders.")
            return results

        confusion_matrix = tf.math.confusion_matrix(
            y_true,
            y_pred,
            num_classes=len(class_names),
        ).numpy()

        total_labeled = int(confusion_matrix.sum())
        correct = int(confusion_matrix.diagonal().sum())
        accuracy = (correct / total_labeled) if total_labeled > 0 else 0.0

        txt_path = os.path.join(img_folder, "perdict_and_evaluate_confusion_matrix.txt")
        try:
            with open(txt_path, "w", encoding="utf-8") as txt_file:
                txt_file.write("CONFUSION MATRIX\n")
                txt_file.write("================\n")
                txt_file.write("Class order\n")
                txt_file.write(f"{class_names}\n\n")
                txt_file.write("(rows=true, cols=pred)\n")
                matrix_rows = confusion_matrix.tolist()
                max_value_len = max((len(str(value)) for row in matrix_rows for value in row), default=1)
                row_label_width = max(len("true\\pred"), max((len(name) for name in class_names), default=0)) + 2
                value_col_width = max(max_value_len, max((len(name) for name in class_names), default=0)) + 2

                header = f"{'true\\pred':<{row_label_width}}" + "".join(
                    f"{name:<{value_col_width}}" for name in class_names
                )
                txt_file.write(header.rstrip() + "\n")

                for class_name, row in zip(class_names, matrix_rows):
                    line = f"{class_name:<{row_label_width}}" + "".join(
                        f"{str(value):<{value_col_width}}" for value in row
                    )
                    txt_file.write(line.rstrip() + "\n")

                txt_file.write("\n")
                txt_file.write("METRICS\n")
                txt_file.write("=======\n")
                txt_file.write(f"accuracy: {accuracy:.6f}\n")
                txt_file.write(f"labeled_samples: {total_labeled}\n\n")
                txt_file.write("HYPERPARAMETERS\n")
                txt_file.write("===============\n")
                txt_file.write(f"decision_threshold: {decision_threshold}\n")
                txt_file.write(f"image_height: {image_size[0]}\n")
                txt_file.write(f"image_width: {image_size[1]}\n")
                txt_file.write("\nRESULTS\n")
                txt_file.write("=======\n")
                txt_file.write("image_path | actual_label | predicted_label | prediction_score\n")
                for row in results:
                    txt_file.write(
                        f"{row['image_path']} | {row['actual_label']} | "
                        f"{row['predicted_label']} | {row['prediction_score']:.6f}\n"
                    )
            print(f"perdict_and_evaluate TXT saved to: {txt_path}")
        except OSError as exc:
            print(f"Could not write evaluation TXT: {exc}")

        return results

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

        if not os.path.isfile(model_path):
            print(f"Model file not found: {model_path}")
            return

        try:
            model = tf.keras.models.load_model(model_path)
        except Exception as exc:
            print(f"Error loading model: {exc}")
            return

        # Load class names 
        class_names = []
        class_names_file = os.path.join(
            os.path.dirname(model_path), "brain_model_classes.json"
        )
        if os.path.isfile(class_names_file):
            try:
                with open(class_names_file, "r", encoding="utf-8") as fh:
                    payload = json.load(fh)
                    class_names = [str(n) for n in payload.get("class_names", [])]
            except (json.JSONDecodeError, OSError):
                pass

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
        output_root = os.path.join(output_parent, "probabilistic_detections")

        #  Collect image paths 
        image_paths = []
        for dirpath, _, filenames in os.walk(test_root):
            for name in sorted(filenames):
                if os.path.splitext(name)[1].lower() in supported_exts:
                    image_paths.append(os.path.join(dirpath, name))

        if not image_paths:
            print("No images found for probabilistic detection.")
            return

        print(f"\nProbabilistic tumor detection (MC saliency)")
        print(f"  Images       : {len(image_paths)}")
        print(f"  MC samples   : {n_samples}")
        print(f"  Output folder: {output_root}")

        font = ImageFont.load_default()
        summary_rows = []

        for image_path in image_paths:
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

            #  Stage 2: MC saliency for probabilistic localisation 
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

            #  Derive bounding box from 40 % threshold 
            binary = heatmap_arr >= 0.4
            rows = np.where(binary.any(axis=1))[0]
            cols = np.where(binary.any(axis=0))[0]

            draw = ImageDraw.Draw(orig_pil)

            if len(rows) > 0 and len(cols) > 0:
                y1, y2 = int(rows[0]), int(rows[-1])
                x1, x2 = int(cols[0]), int(cols[-1])

                # Box colour: green = confident (low uncertainty), red = uncertain
                norm_unc = min(uncertainty / 0.15, 1.0)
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
            rel_path = os.path.relpath(image_path, os.path.dirname(test_root))
            out_path = os.path.join(output_root, rel_path)
            # Convert .tif/.tiff to .png for wider tool compatibility
            if os.path.splitext(out_path)[1].lower() in {".tif", ".tiff"}:
                out_path = os.path.splitext(out_path)[0] + ".png"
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
            summary_path = os.path.join(output_root, "detection_summary.txt")
            try:
                os.makedirs(output_root, exist_ok=True)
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
