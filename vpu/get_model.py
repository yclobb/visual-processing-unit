"""Download YAMNet (about 14 MB, from Qualcomm AI Hub and the TensorFlow models repository) into models/yamnet/.
Only key lines ("key A minor") use it; without it everything else works and live_hear.py prints one warning."""
import io
import os
import urllib.request
import zipfile

MODEL = ('https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/yamnet/releases/v0.68.0/'
         'yamnet-onnx-float.zip')
NAMES = 'https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv'
FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models', 'yamnet')


def fetch(url):
    with urllib.request.urlopen(url) as response:
        return response.read()


def save(name, data):
    with open(os.path.join(FOLDER, name), 'wb') as f:
        f.write(data)


if __name__ == '__main__':
    os.makedirs(FOLDER, exist_ok=True)
    save('yamnet_class_map.csv', fetch(NAMES))
    archive = zipfile.ZipFile(io.BytesIO(fetch(MODEL)))
    for member in archive.namelist():
        if os.path.basename(member) in ('yamnet.onnx', 'yamnet.data'):      # only these two, always into FOLDER
            save(os.path.basename(member), archive.read(member))
    print('saved to', os.path.normpath(FOLDER))
