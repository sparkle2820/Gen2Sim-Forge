"""Pin the research consumer's purpose and byte-reference boundaries.

These small file fixtures test admission and relocation errors. Actual MuJoCo
and Gaussian rendering are validated separately with the delivered asset bytes.
"""
import hashlib
import json

import pytest

from bundle_runtime import BundleError, load_bundle

@pytest.fixture
def packet(tmp_path):
    asset = tmp_path / 'assets/G01'
    asset.mkdir(parents=True)
    payload = asset / 'payload.bin'
    payload.write_bytes(b'research-asset')
    reference = {'path': 'payload.bin', 'sha256': hashlib.sha256(payload.read_bytes()).hexdigest()}
    package = {'asset_id': 'G01', 'physics': {'canonical_mesh': reference, 'mjcf': reference, 'collision_hulls': [reference]}, 'appearance': {'artifact': reference}, 'provenance': {key: reference for key in ['scene_wrapper', 'visual_mesh', 'source_texture', 'source_textured_visual', 'qa_report']}}
    manifest = asset / 'package.json'
    manifest.write_text(json.dumps(package))
    document = {'schema': 'gen2sim2real_private_replay_bundle_v1', 'allowed_uses': ['private_research_replay'], 'public_release': 'HOLD', 'assets': {'G01': {'package': 'assets/G01/package.json'}}, 'files': {p.relative_to(tmp_path).as_posix(): {'bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in [payload, manifest]}}
    target = tmp_path / 'bundle.json'
    target.write_text(json.dumps(document))
    return target, document, payload

def test_exact_relative_packet_loads(packet):
    """A content-bound private packet resolves independently of the cwd."""
    target, _, _ = packet
    assert load_bundle(target, purpose='private_research_replay')['assets']['G01']

def test_public_consumer_rejects_private_packet(packet):
    """Research evidence cannot authorize a caller's public-render use."""
    target, _, _ = packet
    with pytest.raises(BundleError, match='outside'):
        load_bundle(target, purpose='public_render')

def test_changed_gaussian_or_mesh_bytes_rejected(packet):
    """Same-sized byte substitution is rejected by the actual consumer."""
    target, _, payload = packet
    payload.write_bytes(b'RESEARCH-ASSET')
    with pytest.raises(BundleError, match='identity differs'):
        load_bundle(target, purpose='private_research_replay')

def test_absolute_dependency_rejected(packet):
    """A machine-specific absolute member cannot enter the replay contract."""
    target, document, payload = packet
    document['files'][str(payload.resolve())] = document['files'].pop('assets/G01/payload.bin')
    target.write_text(json.dumps(document))
    with pytest.raises(BundleError, match='relative'):
        load_bundle(target, purpose='private_research_replay')

def test_empty_asset_packet_rejected(packet):
    """An empty manifest must not yield a misleading successful asset check."""
    target, document, _ = packet
    document['assets'] = {}
    target.write_text(json.dumps(document))
    with pytest.raises(BundleError, match='bound assets'):
        load_bundle(target, purpose='private_research_replay')
