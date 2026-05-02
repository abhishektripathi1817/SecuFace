# Lightweight adversarial attack smoke test for dashboard use.

import os
import sys
import warnings

import numpy as np

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
from art.estimators.classification import KerasClassifier
from tensorflow.keras.models import load_model

from attacks import create_attack
from configs import path
from data_loader import load_dataset
from sklearn.metrics import accuracy_score

warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')
try:
    tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
except Exception:
    pass


def _load_model_for_dataset(dataset):
    model_dir = os.path.join(path, 'models', dataset)
    robust_model_path = os.path.join(model_dir, dataset + '_vgg16_robust_classifier.h5')
    base_model_path = os.path.join(model_dir, dataset + '_vgg16_model.h5')

    if os.path.exists(robust_model_path):
        print('Loaded robust model:', robust_model_path)
        return load_model(robust_model_path)
    if os.path.exists(base_model_path):
        print('Loaded standard model:', base_model_path)
        return load_model(base_model_path)

    raise FileNotFoundError(
        'No model file found for dataset {}. Expected one of: {}, {}'
        .format(dataset, robust_model_path, base_model_path)
    )


def main():
    dataset = input('Enter dataset to be used (brain_mri, mnist, cifar, ddsm, lidc)\n').strip()
    attack_type = input('Enter attack to be used (fgsm, pgd, bim)\n').strip()
    sample_count_text = input('Enter sample count for smoke test (default 64)\n').strip()
    sample_count = int(sample_count_text) if sample_count_text else 64

    x_train, y_train, x_test, y_test = load_dataset(dataset, path, aug=False)
    model = _load_model_for_dataset(dataset)

    sample_count = max(1, min(sample_count, x_test.shape[0]))
    x_train = x_train[:sample_count]
    y_train = y_train[:sample_count]
    x_test = x_test[:sample_count]
    y_test = y_test[:sample_count]

    print('Smoke test sample count:', sample_count)
    print('x_train shape:', x_train.shape)
    print('y_train.shape', y_train.shape)
    print('x_test.shape', x_test.shape)
    print('y_test.shape', y_test.shape)

    classifier = KerasClassifier(clip_values=(0, 1), model=model, use_logits=False)
    clean_train_acc = accuracy_score(y_train, (classifier.predict(x_train) > 0.5))
    clean_test_acc = accuracy_score(y_test, (classifier.predict(x_test) > 0.5))
    print('Accuracy of original classifier on training subset: %.2f%%' % (clean_train_acc * 100))
    print('Accuracy of original classifier on test subset: %.2f%%' % (clean_test_acc * 100))

    attacker = create_attack(attack_type, classifier)
    x_test_adv = attacker.generate(x_test)
    x_train_adv = attacker.generate(x_train)

    adv_train_acc = accuracy_score(y_train, (classifier.predict(x_train_adv) > 0.5))
    adv_test_acc = accuracy_score(y_test, (classifier.predict(x_test_adv) > 0.5))
    print('Accuracy of original classifier on adversarial training subset: %.2f%%' % (adv_train_acc * 100))
    print('Accuracy of original classifier on adversarial test subset: %.2f%%' % (adv_test_acc * 100))


if __name__ == '__main__':
    tf.compat.v1.disable_eager_execution()
    sys.exit(main())