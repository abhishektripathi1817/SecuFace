# Adversarial Learning
# Loads in dataset and preprocesses data, splits data into train and test sets
# Aneja Lab | Yale School of Medicine
# Marina Joel
# Created (10/16/20)
# Updated (12/22/20)

# import dependencies
import tensorflow as tf
import numpy as np
import os
from sklearn.model_selection import train_test_split
from utils import __resize_array_images
import cv2
import random


def _dataset_dir(base_path, dataset):
    return os.path.join(base_path, dataset)


def _load_required_npy(dataset_dir, required_files, dataset):
    missing = [name for name in required_files if not os.path.exists(os.path.join(dataset_dir, name))]
    if missing:
        missing_joined = ", ".join(missing)
        raise FileNotFoundError(
            "Missing dataset files for '{}' in '{}'. Missing: {}. "
            "Place the files there or set ADV_IMAGING_DATA_PATH to your dataset root."
            .format(dataset, dataset_dir, missing_joined)
        )


def _prepare_lidc_from_raw(dataset_dir):
    raw_x = os.path.join(dataset_dir, 'LIDC_2D_X.npy')
    raw_y = os.path.join(dataset_dir, 'LIDC_2D_Y.npy')
    if not (os.path.exists(raw_x) and os.path.exists(raw_y)):
        return False

    x = np.load(raw_x)
    y = np.load(raw_y)
    x_noncancer, x_cancer = [], []
    for i in range(x.shape[0]):
        if y[i] == 0:
            x_noncancer.append(x[i])
        else:
            x_cancer.append(x[i])

    x_noncancer = np.array(x_noncancer)
    x_cancer = np.array(x_cancer)
    max_per_class = min(1300, x_noncancer.shape[0], x_cancer.shape[0])
    if max_per_class == 0:
        raise ValueError("LIDC raw files were found, but one class has zero samples.")

    noncancer_indices = random.sample(range(x_noncancer.shape[0]), max_per_class)
    cancer_indices = random.sample(range(x_cancer.shape[0]), max_per_class)
    x_noncancer = x_noncancer[noncancer_indices]
    x_cancer = x_cancer[cancer_indices]
    y_noncancer = np.zeros((max_per_class,), dtype=np.int32)
    y_cancer = np.ones((max_per_class,), dtype=np.int32)

    x_balanced = np.concatenate((x_cancer, x_noncancer))
    y_balanced = np.concatenate((y_cancer, y_noncancer))
    x_train, x_test, y_train, y_test = train_test_split(
        x_balanced, y_balanced, test_size=0.33, random_state=42
    )
    y_train = tf.keras.utils.to_categorical(y_train, 2)
    y_test = tf.keras.utils.to_categorical(y_test, 2)

    np.save(os.path.join(dataset_dir, 'x_train.npy'), x_train)
    np.save(os.path.join(dataset_dir, 'x_test.npy'), x_test)
    np.save(os.path.join(dataset_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(dataset_dir, 'y_test.npy'), y_test)
    return True


def _prepare_ddsm_from_raw(dataset_dir):
    train_x = os.path.join(dataset_dir, 'CBIS_DDSM_x.npy')
    train_y = os.path.join(dataset_dir, 'CBIS_DDSM_y.npy')
    test_x = os.path.join(dataset_dir, 'CBIS_DDSM_Test_x.npy')
    test_y = os.path.join(dataset_dir, 'CBIS_DDSM_Test_y.npy')
    if not (os.path.exists(train_x) and os.path.exists(train_y) and os.path.exists(test_x) and os.path.exists(test_y)):
        return False

    x_train = np.load(train_x)
    y_train = np.load(train_y)
    x_test = np.load(test_x)
    y_test = np.load(test_y)
    y_train = tf.keras.utils.to_categorical(y_train, 2)
    y_test = tf.keras.utils.to_categorical(y_test, 2)
    x = np.concatenate((x_train, x_test))
    y = np.concatenate((y_train, y_test))
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.33, random_state=42)

    np.save(os.path.join(dataset_dir, 'x_train.npy'), x_train)
    np.save(os.path.join(dataset_dir, 'x_test.npy'), x_test)
    np.save(os.path.join(dataset_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(dataset_dir, 'y_test.npy'), y_test)
    return True


def _prepare_mnist_from_tf(dataset_dir):
    os.makedirs(dataset_dir, exist_ok=True)
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)

    # Resize 28x28 grayscale to 32x32 and convert to 3 channels for VGG-style models.
    x_train = __resize_array_images(x_train, 32)
    x_train = np.stack((x_train, x_train, x_train), axis=3)
    x_test = __resize_array_images(x_test, 32)
    x_test = np.stack((x_test, x_test, x_test), axis=3)

    y_train = tf.keras.utils.to_categorical(y_train, 10)
    y_test = tf.keras.utils.to_categorical(y_test, 10)
    np.save(os.path.join(dataset_dir, 'x_train.npy'), x_train)
    np.save(os.path.join(dataset_dir, 'x_test.npy'), x_test)
    np.save(os.path.join(dataset_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(dataset_dir, 'y_test.npy'), y_test)


def _prepare_cifar_from_tf(dataset_dir):
    os.makedirs(dataset_dir, exist_ok=True)
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    y_train = tf.keras.utils.to_categorical(y_train, 10)
    y_test = tf.keras.utils.to_categorical(y_test, 10)
    np.save(os.path.join(dataset_dir, 'x_train.npy'), x_train)
    np.save(os.path.join(dataset_dir, 'x_test.npy'), x_test)
    np.save(os.path.join(dataset_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(dataset_dir, 'y_test.npy'), y_test)


# Function to load, preprocess, and split data into train/test sets
# Employed (10/16/20)
# Debugged (12/22/20)
# Created By Marina Joel
def load_dataset(dataset, path, aug):
    dataset_dir = _dataset_dir(path, dataset)
    if dataset == 'brain_mri':
        # # read in brain mri dataset
        # if aug == False:
            # use un-augmented dataset for training
            _load_required_npy(dataset_dir, [
                '2000_normal_images.npy',
                '2000_normal_labels.npy',
                '2000_tumor_images.npy',
                '2000_tumor_labels.npy'
            ], dataset)
            normal_images = np.load(os.path.join(dataset_dir, '2000_normal_images.npy'))
            normal_labels = np.load(os.path.join(dataset_dir, '2000_normal_labels.npy'))
            tumor_images = np.load(os.path.join(dataset_dir, '2000_tumor_images.npy'))
            tumor_labels = np.load(os.path.join(dataset_dir, '2000_tumor_labels.npy'))
            x = np.concatenate((normal_images, tumor_images))
            y = np.concatenate((normal_labels, tumor_labels))
            # split dataset into training and testing sets
            x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.33, random_state=42)
            # convert class vectors to binary class matrices
            y_train = tf.keras.utils.to_categorical(y_train, 2)
            y_test = tf.keras.utils.to_categorical(y_test, 2)
        # elif aug == True:
        # # read in augmented dataset
        #     path = '/mys3bucket/' + dataset + '/'
        #     x_train = np.load(path + 'x_train_aug.npy')
        #     x_train = np.squeeze(x_train, axis=1)
        #     y_train = np.load(path + 'y_train_aug.npy')
        #     y_train = np.squeeze(y_train, axis=1)
        #     x_test = np.load(path + '/' + 'x_test.npy')
        #     y_test = np.load(path + '/' + 'y_test.npy')

    elif dataset == 'mnist':
        # read in MNIST dataset
        # (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
        # x_train = np.expand_dims(x_train, -1)
        # x_test = np.expand_dims(x_test, -1)
        #
        # # resize images from 28x28 to 32x32, change from 1 channel to 3 channels
        # x_train = __resize_array_images(x_train, 32)
        # x_train = np.stack((x_train, x_train, x_train), axis=3)
        #
        # x_test = __resize_array_images(x_test, 32)
        # x_test = np.stack((x_test, x_test, x_test), axis=3)
        # # convert class vectors to binary class matrices
        # y_train = tf.keras.utils.to_categorical(y_train, 10)
        # y_test = tf.keras.utils.to_categorical(y_test, 10)
        # np.save(path + 'x_train.npy', x_train)
        # np.save(path + 'x_test.npy', x_test)
        # np.save(path + 'y_train.npy', y_train)
        # np.save(path + 'y_test.npy', y_test)
        if not os.path.exists(os.path.join(dataset_dir, 'x_train.npy')):
            _prepare_mnist_from_tf(dataset_dir)
        _load_required_npy(dataset_dir, ['x_train.npy', 'y_train.npy', 'x_test.npy', 'y_test.npy'], dataset)
        x_train = np.load(os.path.join(dataset_dir, 'x_train.npy'))
        y_train = np.load(os.path.join(dataset_dir, 'y_train.npy'))
        x_test = np.load(os.path.join(dataset_dir, 'x_test.npy'))
        y_test = np.load(os.path.join(dataset_dir, 'y_test.npy'))
    elif dataset == 'ddsm':
        if aug == False:
            # read in CBIS-DDSM dataset
            # x_train = np.load(path + 'CBIS_DDSM_x.npy')
            # y_train = np.load(path + 'CBIS_DDSM_y.npy')
            # x_test = np.load(path + 'CBIS_DDSM_Test_x.npy')
            # y_test = np.load(path + 'CBIS_DDSM_Test_y.npy')
            # y_train = tf.keras.utils.to_categorical(y_train, 2)
            # y_test = tf.keras.utils.to_categorical(y_test, 2)
            # x = np.concatenate((x_train, x_test))
            # y = np.concatenate((y_train, y_test))
            # x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.33, random_state=42)
            # np.save(path + 'x_train.npy', x_train)
            # np.save(path + 'x_test.npy', x_test)
            # np.save(path + 'y_train.npy', y_train)
            # np.save(path + 'y_test.npy', y_test)
            if not _prepare_ddsm_from_raw(dataset_dir):
                _load_required_npy(dataset_dir, ['x_train.npy', 'y_train.npy', 'x_test.npy', 'y_test.npy'], dataset)
            x_train = np.load(os.path.join(dataset_dir, 'x_train.npy'))
            y_train = np.load(os.path.join(dataset_dir, 'y_train.npy'))
            x_test = np.load(os.path.join(dataset_dir, 'x_test.npy'))
            y_test = np.load(os.path.join(dataset_dir, 'y_test.npy'))
        elif aug == True:
            _load_required_npy(dataset_dir, ['x_train_aug.npy', 'y_train_aug.npy', 'x_test.npy', 'y_test.npy'], dataset)
            x_train = np.load(os.path.join(dataset_dir, 'x_train_aug.npy'))
            x_train = np.squeeze(x_train, axis=1)
            y_train = np.load(os.path.join(dataset_dir, 'y_train_aug.npy'))
            y_train = np.squeeze(y_train, axis=1)
            x_test = np.load(os.path.join(dataset_dir, 'x_test.npy'))
            y_test = np.load(os.path.join(dataset_dir, 'y_test.npy'))



    elif dataset == 'cifar':
        if not os.path.exists(os.path.join(dataset_dir, 'x_train.npy')):
            _prepare_cifar_from_tf(dataset_dir)
        _load_required_npy(dataset_dir, ['x_train.npy', 'y_train.npy', 'x_test.npy', 'y_test.npy'], dataset)
        x_train = np.load(os.path.join(dataset_dir, 'x_train.npy'))
        y_train = np.load(os.path.join(dataset_dir, 'y_train.npy'))
        x_test = np.load(os.path.join(dataset_dir, 'x_test.npy'))
        y_test = np.load(os.path.join(dataset_dir, 'y_test.npy'))

    elif dataset == 'lidc':
        if aug == False:
    #         # # read in LIDC dataset
    #         x = np.load(path + 'LIDC_2D_X.npy')
    #         y = np.load(path + 'LIDC_2D_Y.npy')
    #         x_noncancer = []
    #         y_noncancer = []
    #         x_cancer = []
    #         y_cancer = []
    #         for i in range(x.shape[0]):
    #             if y[i] == 0:
    #                 x_noncancer.append(x[i])
    #                 y_noncancer.append(0)
    #             else:
    #                 x_cancer.append(x[i])
    #                 y_cancer.append(1)
    #
    #         x_noncancer = np.array(x_noncancer)
    #         y_noncancer = np.array(y_noncancer)
    #         x_cancer = np.array(x_cancer)
    #         y_cancer = np.array(y_cancer)
    #
    #
    #         noncancer_indices = random.sample(range(x_noncancer.shape[0]), 1300)
    #         x_noncancer = x_noncancer[noncancer_indices]
    #         y_noncancer = y_noncancer[noncancer_indices]
    #
    #         cancer_indices = random.sample(range(x_cancer.shape[0]), 1300)
    #         x_cancer = x_cancer[cancer_indices]
    #         y_cancer = y_cancer[cancer_indices]
    #
    #         # print(x_noncancer.shape)
    #         # print(x_cancer.shape)
    #
    #         x = np.concatenate((x_cancer, x_noncancer))
    #         y = np.concatenate((y_cancer, y_noncancer))
    #         # split dataset into training and testing sets
    #         x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.33, random_state=42)
    #         # convert class vectors to binary class matrices
    #         y_train = tf.keras.utils.to_categorical(y_train, 2)
    #         y_test = tf.keras.utils.to_categorical(y_test, 2)
    #         np.save(path + 'x_train.npy', x_train)
    #         np.save(path + 'x_test.npy', x_test)
    #         np.save(path + 'y_train.npy', y_train)
    #         np.save(path + 'y_test.npy', y_test)
            if not _prepare_lidc_from_raw(dataset_dir):
                _load_required_npy(dataset_dir, ['x_train.npy', 'y_train.npy', 'x_test.npy', 'y_test.npy'], dataset)
            x_train = np.load(os.path.join(dataset_dir, 'x_train.npy'))
            y_train = np.load(os.path.join(dataset_dir, 'y_train.npy'))
            x_test = np.load(os.path.join(dataset_dir, 'x_test.npy'))
            y_test = np.load(os.path.join(dataset_dir, 'y_test.npy'))
        elif aug == True:
            _load_required_npy(dataset_dir, ['x_train_aug.npy', 'y_train_aug.npy', 'x_test.npy', 'y_test.npy'], dataset)
            x_train = np.load(os.path.join(dataset_dir, 'x_train_aug.npy'))
            x_train = np.squeeze(x_train, axis=1)
            y_train = np.load(os.path.join(dataset_dir, 'y_train_aug.npy'))
            y_train = np.squeeze(y_train, axis=1)
            x_test = np.load(os.path.join(dataset_dir, 'x_test.npy'))
            y_test = np.load(os.path.join(dataset_dir, 'y_test.npy'))


    # convert integers to floats
    x_train = x_train.astype('float32')
    x_test = x_test.astype('float32')
    y_train = y_train.astype('float32')
    y_test = y_test.astype('float32')

    # preprocess data (scale images to [0, 1] range
    x_train = cv2.normalize(x_train, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    x_test = cv2.normalize(x_test, None, alpha=0, beta=1, norm_type = cv2.NORM_MINMAX, dtype = cv2.CV_32F)
    return x_train, y_train, x_test, y_test
