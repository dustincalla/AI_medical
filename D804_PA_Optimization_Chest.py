import os
import numpy as np
import tensorflow as tf


class D804_PA_Optimization_Chest:
    def __init__(self, set_result_path_value_chest):
        self.result_path = set_result_path_value_chest

    def generate_model(self):

        image_size = (224, 224)
        batch_size = 16
        train_learning_rate = 3e-4
        fine_tune_learning_rate = 5e-5
        train_epochs = 20
        fine_tune_end_epoch = 30
        decision_threshold = 0.90
        save_path = "Z:\Software_projects\master_class\d804-Advanced AI for Computer Scientists"
        model_output_path = os.path.join(save_path, "chest_xray_Optimization_model.keras")
        threshold_output_path = os.path.join(save_path, "chest_xray_Optimization_threshold.txt")

        if not os.path.isdir(self.result_path):
            print(f"Result path does not exist: {self.result_path}")
            return None

        # If caller passes a split folder (train/val/test), promote to dataset root.
        dataset_path = self.result_path
        base_name = os.path.basename(os.path.normpath(dataset_path)).lower()
        if base_name in {"train", "val", "test"}:
            parent = os.path.dirname(dataset_path)
            has_parent_splits = all(
                os.path.isdir(os.path.join(parent, split_name))
                for split_name in ["train", "val", "test"]
            )
            if has_parent_splits:
                dataset_path = parent
                print(f"Using dataset root inferred from split folder: {dataset_path}")

        def _build_flat_file_dataset(file_paths, labels):
            path_ds = tf.data.Dataset.from_tensor_slices(file_paths)
            label_ds = tf.data.Dataset.from_tensor_slices(labels)

            def _load_image(path, label):
                image = tf.io.read_file(path)
                image = tf.image.decode_image(image, channels=3, expand_animations=False)
                image = tf.image.resize(image, image_size)
                image = tf.cast(image, tf.float32)
                return image, tf.cast(label, tf.float32)

            ds = tf.data.Dataset.zip((path_ds, label_ds))
            ds = ds.map(_load_image, num_parallel_calls=tf.data.AUTOTUNE)
            return ds

        train_dir = os.path.join(dataset_path, "train")
        val_dir = os.path.join(dataset_path, "val")
        test_dir = os.path.join(dataset_path, "test")

        has_split_dirs = all(os.path.isdir(folder) for folder in [train_dir, val_dir, test_dir])

        if has_split_dirs:
            train_ds = tf.keras.utils.image_dataset_from_directory(
                train_dir,
                labels="inferred",
                label_mode="binary",
                image_size=image_size,
                batch_size=batch_size,
                shuffle=True,
                seed=42,
            )
            val_ds = tf.keras.utils.image_dataset_from_directory(
                val_dir,
                labels="inferred",
                label_mode="binary",
                image_size=image_size,
                batch_size=batch_size,
                shuffle=False,
            )
            test_ds = tf.keras.utils.image_dataset_from_directory(
                test_dir,
                labels="inferred",
                label_mode="binary",
                image_size=image_size,
                batch_size=batch_size,
                shuffle=False,
            )
        else:
            class_dirs = [
                d
                for d in os.listdir(dataset_path)
                if os.path.isdir(os.path.join(dataset_path, d))
            ]

            if class_dirs:
                train_ds = tf.keras.utils.image_dataset_from_directory(
                    dataset_path,
                    labels="inferred",
                    label_mode="binary",
                    validation_split=0.2,
                    subset="training",
                    seed=42,
                    image_size=image_size,
                    batch_size=batch_size,
                )
                val_ds = tf.keras.utils.image_dataset_from_directory(
                    dataset_path,
                    labels="inferred",
                    label_mode="binary",
                    validation_split=0.2,
                    subset="validation",
                    seed=42,
                    image_size=image_size,
                    batch_size=batch_size,
                )
                test_ds = val_ds
            else:
                supported_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
                file_paths = []
                labels = []

                for name in os.listdir(dataset_path):
                    full_path = os.path.join(dataset_path, name)
                    if not os.path.isfile(full_path):
                        continue
                    if os.path.splitext(name)[1].lower() not in supported_exts:
                        continue

                    lower_name = name.lower()
                    if "pneumonia" in lower_name:
                        label = 1.0
                    elif "normal" in lower_name:
                        label = 0.0
                    else:
                        continue

                    file_paths.append(full_path)
                    labels.append(label)

                if len(file_paths) < 8:
                    print("Could not create a supervised training dataset from result_path.")
                    print("Expected one of these formats:")
                    print("1) train/val/test directories with NORMAL and PNEUMONIA subfolders")
                    print("2) NORMAL and PNEUMONIA subfolders directly under result_path")
                    print("3) flat files named with 'normal' or 'pneumonia' in filename")
                    return None

                total_count = len(file_paths)
                train_end = int(0.7 * total_count)
                val_end = int(0.85 * total_count)

                train_ds = _build_flat_file_dataset(file_paths[:train_end], labels[:train_end])
                val_ds = _build_flat_file_dataset(file_paths[train_end:val_end], labels[train_end:val_end])
                test_ds = _build_flat_file_dataset(file_paths[val_end:], labels[val_end:])

                train_ds = train_ds.shuffle(256, seed=42).batch(batch_size)
                val_ds = val_ds.batch(batch_size)
                test_ds = test_ds.batch(batch_size)

        autotune = tf.data.AUTOTUNE
        train_ds = train_ds.prefetch(autotune)
        val_ds = val_ds.prefetch(autotune)
        test_ds = test_ds.prefetch(autotune)

        data_augmentation = tf.keras.Sequential(
            [
                tf.keras.layers.RandomFlip("horizontal"),
                tf.keras.layers.RandomRotation(0.05),
                tf.keras.layers.RandomZoom(0.1),
            ],
            name="augmentation",
        )

        # Count class samples BEFORE building the model so we can correct the
        # Dense output bias and create balanced training batches.
        normal_count = 0
        pneumonia_count = 0
        for _, batch_labels in train_ds:
            values = tf.cast(tf.reshape(batch_labels, [-1]), tf.float32).numpy()
            pneumonia_count += int((values >= 0.5).sum())
            normal_count += int((values < 0.5).sum())
        print(f"Training samples — NORMAL: {normal_count}, PNEUMONIA: {pneumonia_count}")

        if normal_count > 0 and pneumonia_count > 0:
            # Setting the bias to log(P/N) means the first forward-pass prediction
            # already matches the training base rate, preventing the sigmoid from
            # immediately saturating toward the majority class (PNEUMONIA).
            bias_init = float(np.log(pneumonia_count / normal_count))

            # Balanced batches: interleave 50/50 from each class every step so
            # gradient updates can never ignore NORMAL images regardless of ratio.
            unbatched = train_ds.unbatch()
            normal_ds_bal = (
                unbatched.filter(lambda img, lbl: tf.squeeze(lbl) < 0.5)
                .shuffle(1024, seed=42)
                .repeat()
            )
            pneumonia_ds_bal = (
                unbatched.filter(lambda img, lbl: tf.squeeze(lbl) >= 0.5)
                .shuffle(1024, seed=42)
                .repeat()
            )
            train_fit_ds = (
                tf.data.experimental.sample_from_datasets(
                    [normal_ds_bal, pneumonia_ds_bal],
                    weights=[0.5, 0.5],
                    seed=42,
                )
                .batch(batch_size)
                .prefetch(autotune)
            )
            steps_per_epoch = max(1, (2 * min(normal_count, pneumonia_count)) // batch_size)
            class_weight = None
            print(f"Balanced sampling active — steps_per_epoch: {steps_per_epoch}, bias_init: {bias_init:.3f}")
        else:
            bias_init = 0.0
            train_fit_ds = train_ds
            steps_per_epoch = None
            class_weight = None
            print("Could not build balanced dataset; training without resampling.")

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
        x = tf.keras.layers.Dropout(0.3)(x)
        outputs = tf.keras.layers.Dense(
            1,
            activation="sigmoid",
            bias_initializer=tf.keras.initializers.Constant(bias_init),
        )(x)
        model = tf.keras.Model(inputs, outputs, name="chest_xray_classifier")

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=train_learning_rate),
            loss=tf.keras.losses.BinaryCrossentropy(),
            metrics=[
                "accuracy",
                tf.keras.metrics.Precision(name="precision"),
                tf.keras.metrics.Recall(name="recall"),
                tf.keras.metrics.AUC(name="auc"),
            ],
        )

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_auc",
                patience=7,
                restore_best_weights=True,
                mode="max",
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=model_output_path,
                monitor="val_auc",
                mode="max",
                save_best_only=True,
            ),
        ]

        print("Starting model training...")
        model.fit(
            train_fit_ds,
            validation_data=val_ds,
            epochs=train_epochs,
            steps_per_epoch=steps_per_epoch,
            callbacks=callbacks,
            verbose=1,
            class_weight=class_weight,
        )

        # Fine-tune the upper part of the backbone with a smaller learning rate.
        base_model.trainable = True
        for layer in base_model.layers[:-40]:
            layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=fine_tune_learning_rate),
            loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.01),
            metrics=[
                "accuracy",
                tf.keras.metrics.Precision(name="precision"),
                tf.keras.metrics.Recall(name="recall"),
                tf.keras.metrics.AUC(name="auc"),
            ],
        )

        print("Starting fine-tuning...")
        model.fit(
            train_fit_ds,
            validation_data=val_ds,
            epochs=fine_tune_end_epoch,
            initial_epoch=train_epochs,
            steps_per_epoch=steps_per_epoch,
            callbacks=callbacks,
            verbose=1,
            class_weight=class_weight,
        )

        # Tune decision threshold from validation predictions.
        val_scores = []
        val_labels = []
        for val_images, val_batch_labels in val_ds:
            batch_scores = model.predict(val_images, verbose=0).reshape(-1)
            batch_labels = tf.cast(tf.reshape(val_batch_labels, [-1]), tf.float32).numpy().reshape(-1)
            val_scores.extend(batch_scores.tolist())
            val_labels.extend(batch_labels.tolist())

        if val_scores:
            labels_arr = np.array(val_labels, dtype=np.float32)
            scores_arr = np.array(val_scores, dtype=np.float32)

            best_threshold = decision_threshold
            best_error = float("inf")
            best_accuracy = -1.0
            best_specificity = -1.0
            best_recall = -1.0

            unique_scores = sorted(set(float(s) for s in scores_arr.tolist()))
            candidate_thresholds = [0.0]
            candidate_thresholds.extend(unique_scores)
            # Also test just above each score so we can move decision boundaries
            # between observed points (important with >= threshold logic).
            for score in unique_scores:
                candidate_thresholds.append(min(1.0, np.nextafter(score, 1.0)))
            candidate_thresholds.append(1.0)
            candidate_thresholds = sorted(set(candidate_thresholds))

            for threshold in candidate_thresholds:
                preds = (scores_arr > threshold).astype(np.float32)
                tn = float(np.sum((preds == 0) & (labels_arr == 0)))
                tp = float(np.sum((preds == 1) & (labels_arr == 1)))
                fp = float(np.sum((preds == 1) & (labels_arr == 0)))
                fn = float(np.sum((preds == 0) & (labels_arr == 1)))

                error = fp + fn
                accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-7)
                specificity = tn / (tn + fp + 1e-7)
                recall = tp / (tp + fn + 1e-7)

                if (
                    error < best_error
                    or (error == best_error and accuracy > best_accuracy)
                    or (
                        error == best_error
                        and accuracy == best_accuracy
                        and specificity > best_specificity
                    )
                    or (
                        error == best_error
                        and accuracy == best_accuracy
                        and specificity == best_specificity
                        and recall > best_recall
                    )
                ):
                    best_threshold = float(threshold)
                    best_error = float(error)
                    best_accuracy = float(accuracy)
                    best_specificity = float(specificity)
                    best_recall = float(recall)

            decision_threshold = best_threshold
            print(
                f"Validation-tuned threshold: {decision_threshold:.6f} "
                f"(errors={best_error:.0f}, acc={best_accuracy:.4f}, spec={best_specificity:.4f}, recall={best_recall:.4f})"
            )

        try:
            with open(threshold_output_path, "w", encoding="utf-8") as threshold_file:
                threshold_file.write(f"{decision_threshold:.10f}\n")
            print(f"Saved tuned threshold to: {threshold_output_path}")
        except OSError as exc:
            print(f"Could not save tuned threshold: {exc}")

        print("Evaluating model on test data...")
        test_metrics = model.evaluate(test_ds, return_dict=True, verbose=1)
        print(f"Test metrics: {test_metrics}")

        model.save(model_output_path)
        print(f"Model saved to: {model_output_path}")

        self.training_hyperparams = {
            "image_height": image_size[0],
            "image_width": image_size[1],
            "batch_size": batch_size,
            "train_learning_rate": train_learning_rate,
            "fine_tune_learning_rate": fine_tune_learning_rate,
            "train_epochs": train_epochs,
            "fine_tune_end_epoch": fine_tune_end_epoch,
            "decision_threshold": decision_threshold,
            "normal_count": normal_count,
            "pneumonia_count": pneumonia_count,
            "bias_init": float(bias_init),
            "balanced_sampling": bool(normal_count > 0 and pneumonia_count > 0),
            "steps_per_epoch": int(steps_per_epoch) if steps_per_epoch is not None else "auto",
        }

        return model
        
        
    def validate_images(self, img_folder, model):
        if not os.path.isdir(img_folder):
            print(f"Image folder does not exist: {img_folder}")
            return []

        decision_threshold = float(getattr(self, "decision_threshold", 0.99))

        # Allow either a loaded model object or a path to a saved model.
        if isinstance(model, str):
            if not os.path.isfile(model):
                print(f"Model file does not exist: {model}")
                return []
            threshold_file_path = os.path.join(
                os.path.dirname(model), "chest_xray_Optimization_threshold.txt"
            )
            if os.path.isfile(threshold_file_path):
                try:
                    with open(threshold_file_path, "r", encoding="utf-8") as threshold_file:
                        decision_threshold = float(threshold_file.readline().strip())
                except (ValueError, OSError):
                    pass
            model = tf.keras.models.load_model(model)

        image_size = (224, 224)
        supported_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        image_paths = []

        for dirpath, _, filenames in os.walk(img_folder):
            for name in filenames:
                if os.path.splitext(name)[1].lower() in supported_exts:
                    image_paths.append(os.path.join(dirpath, name))

        if not image_paths:
            print("No supported images found for validation.")
            return []

        def _ground_truth(path):
            parts = [p.upper() for p in os.path.normpath(path).split(os.sep)]
            if "PNEUMONIA" in parts:
                return "PNEUMONIA"
            if "NORMAL" in parts:
                return "NORMAL"
            return None

        results = []
        tp = tn = fp = fn = 0

        for image_path in sorted(image_paths):
            image_bytes = tf.io.read_file(image_path)
            image = tf.image.decode_image(image_bytes, channels=3, expand_animations=False)
            image = tf.image.resize(image, image_size)
            image = tf.cast(image, tf.float32)
            # Do NOT call preprocess_input here — the model already applies it internally.
            image = tf.expand_dims(image, axis=0)

            prediction = model.predict(image, verbose=0)[0][0]
            confidence = float(prediction)

            if confidence > decision_threshold:
                predicted_label = "PNEUMONIA"
            else:
                predicted_label = "NORMAL"

            actual_label = _ground_truth(image_path)
            if actual_label is not None:
                if predicted_label == "PNEUMONIA" and actual_label == "PNEUMONIA":
                    tp += 1
                elif predicted_label == "NORMAL" and actual_label == "NORMAL":
                    tn += 1
                elif predicted_label == "PNEUMONIA" and actual_label == "NORMAL":
                    fp += 1
                else:
                    fn += 1

            print(f"{image_path} -> {predicted_label} ({confidence:.4f})")
            results.append(
                {
                    "image_path": image_path,
                    "actual_label": actual_label or "UNKNOWN",
                    "prediction_score": confidence,
                    "predicted_label": predicted_label,
                }
            )

        labeled = tp + tn + fp + fn
        if labeled > 0:
            accuracy = (tp + tn) / labeled
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

            print(
                f"Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp} | "
                f"acc={accuracy:.4f}, precision={precision:.4f}, recall={recall:.4f}, specificity={specificity:.4f}, f1={f1:.4f}"
            )

            hyperparams = {
                "decision_threshold": decision_threshold,
                "image_height": image_size[0],
                "image_width": image_size[1],
            }
            hyperparams.update(getattr(self, "training_hyperparams", {}))

            matrix_txt_path = os.path.join(img_folder, "Optimized_validation_confusion_matrix.txt")
            matrix_row = {
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
                "accuracy": round(accuracy, 6),
                "precision": round(precision, 6),
                "recall": round(recall, 6),
                "specificity": round(specificity, 6),
                "f1": round(f1, 6),
            }
            for key, value in hyperparams.items():
                matrix_row[f"hp_{key}"] = value

            try:
                with open(matrix_txt_path, "w", encoding="utf-8") as txt_file:
                    txt_file.write("CONFUSION MATRIX\n")
                    txt_file.write("================\n")
                    txt_file.write(f"TN: {tn}\n")
                    txt_file.write(f"FP: {fp}\n")
                    txt_file.write(f"FN: {fn}\n")
                    txt_file.write(f"TP: {tp}\n\n")
                    txt_file.write("METRICS\n")
                    txt_file.write("=======\n")
                    txt_file.write(f"accuracy: {accuracy:.6f}\n")
                    txt_file.write(f"precision: {precision:.6f}\n")
                    txt_file.write(f"recall: {recall:.6f}\n")
                    txt_file.write(f"specificity: {specificity:.6f}\n")
                    txt_file.write(f"f1: {f1:.6f}\n\n")
                    txt_file.write("HYPERPARAMETERS\n")
                    txt_file.write("===============\n")
                    for key, value in matrix_row.items():
                        if key.startswith("hp_"):
                            txt_file.write(f"{key}: {value}\n")
                    txt_file.write("\nRESULTS\n")
                    txt_file.write("=======\n")
                    txt_file.write("image_path | actual_label | predicted_label | prediction_score\n")
                    for row in results:
                        txt_file.write(
                            f"{row['image_path']} | {row['actual_label']} | "
                            f"{row['predicted_label']} | {row['prediction_score']:.6f}\n"
                        )
                print(f"Confusion matrix TXT saved to: {matrix_txt_path}")
            except OSError as exc:
                print(f"Could not write confusion matrix TXT: {exc}")

        return results
         

    def perdict_and_evaluate(self, img_folder, model):
        if not os.path.isdir(img_folder):
            print(f"Image folder does not exist: {img_folder}")
            return []

        decision_threshold = float(getattr(self, "decision_threshold", 0.99))

        # Allow either a loaded model object or a path to a saved model.
        if isinstance(model, str):
            if not os.path.isfile(model):
                print(f"Model file does not exist: {model}")
                return []
            threshold_file_path = os.path.join(
                os.path.dirname(model), "chest_xray_Optimization_threshold.txt"
            )
            if os.path.isfile(threshold_file_path):
                try:
                    with open(threshold_file_path, "r", encoding="utf-8") as threshold_file:
                        decision_threshold = float(threshold_file.readline().strip())
                except (ValueError, OSError):
                    pass
            model = tf.keras.models.load_model(model, compile=False)

        image_size = (224, 224)
        supported_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        image_paths = []

        for dirpath, _, filenames in os.walk(img_folder):
            for name in filenames:
                if os.path.splitext(name)[1].lower() in supported_exts:
                    image_paths.append(os.path.join(dirpath, name))

        if not image_paths:
            print("No supported images found for evaluation.")
            return []

        def _ground_truth(path):
            parts = [p.upper() for p in os.path.normpath(path).split(os.sep)]
            if "PNEUMONIA" in parts:
                return "PNEUMONIA"
            if "NORMAL" in parts:
                return "NORMAL"
            return None

        results = []
        tp = tn = fp = fn = 0

        for image_path in sorted(image_paths):
            image_bytes = tf.io.read_file(image_path)
            image = tf.image.decode_image(image_bytes, channels=3, expand_animations=False)
            image = tf.image.resize(image, image_size)
            image = tf.cast(image, tf.float32)
            image = tf.expand_dims(image, axis=0)

            score = float(model.predict(image, verbose=0)[0][0])
            predicted_label = "PNEUMONIA" if score > decision_threshold else "NORMAL"
            actual_label = _ground_truth(image_path)

            if actual_label is not None:
                if predicted_label == "PNEUMONIA" and actual_label == "PNEUMONIA":
                    tp += 1
                elif predicted_label == "NORMAL" and actual_label == "NORMAL":
                    tn += 1
                elif predicted_label == "PNEUMONIA" and actual_label == "NORMAL":
                    fp += 1
                else:
                    fn += 1

            print(f"{image_path} -> {predicted_label} ({score:.6f})")
            results.append(
                {
                    "image_path": image_path,
                    "actual_label": actual_label or "UNKNOWN",
                    "predicted_label": predicted_label,
                    "prediction_score": score,
                }
            )

        labeled = tp + tn + fp + fn
        if labeled == 0:
            print("Could not build confusion matrix because no NORMAL/PNEUMONIA folder labels were found.")
            return results

        accuracy = (tp + tn) / labeled
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        txt_path = os.path.join(img_folder, "Optimized_perdict_and_evaluate_confusion_matrix.txt")
        try:
            with open(txt_path, "w", encoding="utf-8") as txt_file:
                txt_file.write("CONFUSION MATRIX\n")
                txt_file.write("================\n")
                txt_file.write(f"TN: {tn}\n")
                txt_file.write(f"FP: {fp}\n")
                txt_file.write(f"FN: {fn}\n")
                txt_file.write(f"TP: {tp}\n\n")
                txt_file.write("METRICS\n")
                txt_file.write("=======\n")
                txt_file.write(f"accuracy: {accuracy:.6f}\n")
                txt_file.write(f"precision: {precision:.6f}\n")
                txt_file.write(f"recall: {recall:.6f}\n")
                txt_file.write(f"specificity: {specificity:.6f}\n")
                txt_file.write(f"f1: {f1:.6f}\n\n")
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
    
    def predict(self, img_folder, model):
        if not os.path.isdir(img_folder):
            print(f"Image folder does not exist: {img_folder}")
            return []

        decision_threshold = float(getattr(self, "decision_threshold", 0.99))

        # Allow either a loaded model object or a path to a saved model.
        if isinstance(model, str):
            if not os.path.isfile(model):
                print(f"Model file does not exist: {model}")
                return []
            threshold_file_path = os.path.join(
                os.path.dirname(model), "chest_xray_Optimization_threshold.txt"
            )
            if os.path.isfile(threshold_file_path):
                try:
                    with open(threshold_file_path, "r", encoding="utf-8") as threshold_file:
                        decision_threshold = float(threshold_file.readline().strip())
                except (ValueError, OSError):
                    pass
            model = tf.keras.models.load_model(model, compile=False)

        image_size = (224, 224)
        supported_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        image_paths = []

        for dirpath, _, filenames in os.walk(img_folder):
            for name in filenames:
                if os.path.splitext(name)[1].lower() in supported_exts:
                    image_paths.append(os.path.join(dirpath, name))

        if not image_paths:
            print("No supported images found for prediction.")
            return []

        results = []

        for image_path in sorted(image_paths):
            image_bytes = tf.io.read_file(image_path)
            image = tf.image.decode_image(image_bytes, channels=3, expand_animations=False)
            image = tf.image.resize(image, image_size)
            image = tf.cast(image, tf.float32)
            image = tf.expand_dims(image, axis=0)

            score = float(model.predict(image, verbose=0)[0][0])
            predicted_label = "PNEUMONIA" if score > decision_threshold else "NORMAL"

            print(f"{image_path} -> {predicted_label} ({score:.6f})")
            results.append(
                {
                    "image_path": image_path,
                    "predicted_label": predicted_label,
                    "prediction_score": score,
                }
            )

        return results