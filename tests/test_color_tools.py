import hashlib
import json

from PIL import Image, ImageCms
import pytest

from pixelcue.color_tools import (ImageColorSampler, convert_color, hex_to_rgba,
                                  main, rgb_to_hex, sample_colors)
from pixelcue.visual_analysis import load_image


@pytest.mark.parametrize('value,expected', [('#f08', (255, 0, 136, 255)),
    ('#f08a', (255, 0, 136, 170)), ('123456', (18, 52, 86, 255)),
    ('#12345600', (18, 52, 86, 0)), ('#ABCDEF', (171, 205, 239, 255))])
def test_hex_forms(value, expected):
    assert hex_to_rgba(value) == expected
    assert convert_color(hex=value)['rgba'] == list(expected)


def test_all_channel_values_round_trip():
    for value in range(256):
        rgba = (value, 255 - value, (value * 7) % 256, value)
        assert hex_to_rgba(rgb_to_hex(*rgba)) == rgba
    assert convert_color(rgb=[0, 0, 0], alpha=0)['hexa'] == '#00000000'


@pytest.mark.parametrize('kwargs', [{}, {'hex': '#abc', 'rgb': [1, 2, 3]},
    {'hex': '#abc', 'alpha': 128}, {'hex': '#ab'}, {'hex': '0x123456'},
    {'rgb': [0, 0, 256]}, {'rgb': [True, 0, 0]}, {'rgb': [1.2, 0, 0]},
    {'rgb': [0, 0]}, {'rgb': [0, 0, 0], 'alpha': -1}])
def test_invalid_conversion(kwargs):
    with pytest.raises(ValueError):
        convert_color(**kwargs)


def test_source_pixel_beyond_analysis_resize_and_alpha(tmp_path):
    path = tmp_path / 'large.png'
    image = Image.new('RGBA', (3000, 2), (255, 0, 0, 255))
    image.putpixel((2999, 1), (0, 80, 255, 128))
    image.save(path)
    result = sample_colors(path, [[2999, 1], [0, 0]], background='#fff')
    assert result['source']['dimensions'] == [3000, 2]
    assert result['source']['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert result['samples'][0]['rgba'] == [0, 80, 255, 128]
    assert result['samples'][0]['composited']['rgba'] == [127, 167, 255, 255]
    assert result['samples'][1]['hex'] == '#ff0000'
    json.dumps(result, allow_nan=False)


def test_hidden_rgb_and_single_pixel(tmp_path):
    path = tmp_path / 'transparent.png'
    Image.new('RGBA', (1, 1), (1, 2, 3, 0)).save(path)
    sample = sample_colors(path, [[0, 0]], background='#fff')['samples'][0]
    assert sample['rgba'] == [1, 2, 3, 0]
    assert sample['composited']['hex'] == '#ffffff'
    analysed, metadata = load_image(path)
    assert analysed.getpixel((0, 0)) == (255, 255, 255)
    assert metadata['alpha']['fully_transparent_fraction'] == 1


def test_exif_oriented_coordinates(tmp_path):
    path = tmp_path / 'oriented.png'
    image = Image.new('RGB', (2, 3), 'red')
    image.putpixel((0, 2), (0, 0, 255))
    exif = image.getexif()
    exif[274] = 6
    image.save(path, exif=exif)
    result = sample_colors(path, [[0, 0], [2, 1]])
    assert result['source']['dimensions'] == [3, 2]
    assert result['samples'][0]['hex'] == '#0000ff'
    assert result['samples'][1]['hex'] == '#ff0000'


def test_valid_and_invalid_icc_profiles_are_reported(tmp_path):
    path = tmp_path / 'icc.png'
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    Image.new('RGB', (2, 2), '#336b87').save(path, icc_profile=profile)
    result = sample_colors(path, [[1, 1]])
    assert result['source']['color_handling'] == 'embedded ICC converted to sRGB'
    assert result['samples'][0]['hex'] == '#336b87'
    Image.new('RGB', (2, 2)).save(path, icc_profile=b'not a colour profile')
    result = sample_colors(path, [[0, 0]])
    assert 'provisional' in result['source']['notes'][0]


def test_animated_frame_zero_and_pixel_bound(tmp_path):
    path = tmp_path / 'animation.gif'
    Image.new('RGB', (2, 2), 'red').save(path, save_all=True,
        append_images=[Image.new('RGB', (2, 2), 'blue')])
    result = sample_colors(path, [[0, 0]])
    assert result['samples'][0]['hex'] == '#ff0000'
    assert result['source']['frames'] == 2
    with pytest.raises(ValueError, match='pixel limit'):
        ImageColorSampler(path, max_pixels=3)


@pytest.mark.parametrize('points', [[], [[-1, 0]], [[1, 0]], [[0, 1]], [[0.2, 0]],
    [[False, 0]], [[0]], [[0, 0]] * 1025])
def test_invalid_coordinates(tmp_path, points):
    path = tmp_path / 'one.png'
    Image.new('RGB', (1, 1)).save(path)
    with pytest.raises(ValueError):
        sample_colors(path, points)


def test_cli_json_and_errors(tmp_path, capsys):
    assert main(['convert', '--hex', '#abc']) == 0
    assert json.loads(capsys.readouterr().out)['rgb'] == [170, 187, 204]
    path = tmp_path / 'pixel.png'
    Image.new('RGB', (1, 1), 'red').save(path)
    assert main(['pick', str(path), '--at', '0,0']) == 0
    assert json.loads(capsys.readouterr().out)['samples'][0]['hex'] == '#ff0000'
    with pytest.raises(SystemExit) as error:
        main(['pick', str(path), '--at', 'one,two'])
    assert error.value.code == 2
