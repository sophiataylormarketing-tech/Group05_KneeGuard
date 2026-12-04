"""
test_serial_reader.py — Unit tests for serial telemetry parsing and dual-IMU packet handling.
"""

import time
import numpy as np
import pytest
from kneeguard.serial_reader import KneeGuardSerialReader, TelemetrySample
from kneeguard.calibration import raw_to_load_percent, FootLoadFilter


def _parse_kg_packet_v2():
    reader = KneeGuardSerialReader(mock_mode=True)
    
    # Format V2: $KG,time,rel_angle,w1,x1,y1,z1,w2,x2,y2,z2,fsr
    line = "$KG,10520,35.4,0.950,0.200,0.100,0.050,0.850,0.400,0.250,0.150,1850"
    reader._parse_kg_packet(line)
    
    sample = reader.get_latest()
    assert sample is not None
    assert sample.timestamp_ms == 10520
    assert sample.direct_angle == 35.4
    assert np.allclose(sample.q_thigh, [0.950, 0.200, 0.100, 0.050])
    assert np.allclose(sample.q_shank, [0.850, 0.400, 0.250, 0.150])
    assert sample.fsr_raw == 1850
    assert sample.is_live_sensor is True


def _parse_kg_packet_v1_fallback():
    reader = KneeGuardSerialReader(mock_mode=True)
    
    # Format V1: $KG,time,w1,x1,y1,z1,w2,x2,y2,z2,fsr
    line = "$KG,12000,0.980,0.100,0.050,0.020,0.870,0.350,0.200,0.100,2100"
    reader._parse_kg_packet(line)
    
    sample = reader.get_latest()
    assert sample is not None
    assert sample.timestamp_ms == 12000
    assert sample.direct_angle is None
    assert np.allclose(sample.q_thigh, [0.980, 0.100, 0.050, 0.020])
    assert np.allclose(sample.q_shank, [0.870, 0.350, 0.200, 0.100])
    assert sample.fsr_raw == 2100
    assert sample.is_live_sensor is True


def _is_live_sensor_detection():
    reader = KneeGuardSerialReader(mock_mode=True)
    
    # Stuck on default [1, 0, 0, 0] for both sensors (offline)
    line_stuck = "$KG,5000,0.0,1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,500"
    reader._parse_kg_packet(line_stuck)
    sample = reader.get_latest()
    assert sample.is_live_sensor is False
    
    # Active rotation on Shank (BNO085 online)
    line_active = "$KG,5050,22.0,1.0,0.0,0.0,0.0,0.92,0.38,0.0,0.0,520"
    reader._parse_kg_packet(line_active)
    sample = reader.get_latest()
    assert sample.is_live_sensor is True


def _malformed_packet_handling():
    reader = KneeGuardSerialReader(mock_mode=True)
    initial_dropped = reader.dropped_packets
    
    # Invalid floats
    reader._parse_kg_packet("$KG,abc,invalid,1.0,0,0,0,1.0,0,0,0,100")
    assert reader.dropped_packets == initial_dropped + 1
    
    # Too few tokens
    reader._parse_kg_packet("$KG,1000,1.0,0.0")
    # Should ignore without crashing
    assert reader.get_latest() is None




def _per_sensor_live_and_stuck_detection():
    reader = KneeGuardSerialReader(mock_mode=True)
    
    # Both stuck at [1, 0, 0, 0] (uninitialized default)
    reader._parse_kg_packet("$KG,100,0.0,1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,500")
    s = reader.get_latest()
    assert s.is_live_sensor is False
    assert s.is_thigh_live is False
    assert s.is_shank_live is False
    
    # Thigh live, Shank stuck at [1, 0, 0, 0]
    reader._parse_kg_packet("$KG,200,15.2,0.966,0.259,0.0,0.0,1.0,0.0,0.0,0.0,600")
    s = reader.get_latest()
    assert s.is_live_sensor is True
    assert s.is_thigh_live is True
    assert s.is_shank_live is False
    
    # Shank live, Thigh stuck at [1, 0, 0, 0] (cold / offline)
    reader.reset_liveness()
    reader._parse_kg_packet("$KG,300,28.5,1.0,0.0,0.0,0.0,0.866,0.500,0.0,0.0,700")
    s = reader.get_latest()
    assert s.is_live_sensor is True
    assert s.is_thigh_live is False
    assert s.is_shank_live is True

    # Both live and rotating
    reader._parse_kg_packet("$KG,400,42.1,0.924,0.383,0.0,0.0,0.707,0.707,0.0,0.0,800")
    s = reader.get_latest()
    assert s.is_live_sensor is True
    assert s.is_thigh_live is True
    assert s.is_shank_live is True


def _bridge_exact_telemetry_stream():
    reader = KneeGuardSerialReader(mock_mode=True)
    
    # Simulated exact line output from esp32_kneeguard_bridge.ino
    # Serial.print("$KG,"); Serial.print(now); ... Serial.println(fsrRaw);
    now = 54321
    rel_angle = 32.7
    w1, x1, y1, z1 = 0.985, 0.120, 0.080, 0.065
    w2, x2, y2, z2 = 0.890, 0.350, 0.220, 0.180
    fsr = 2048
    
    line = f"$KG,{now},{rel_angle:.1f},{w1:.3f},{x1:.3f},{y1:.3f},{z1:.3f},{w2:.3f},{x2:.3f},{y2:.3f},{z2:.3f},{fsr}"
    reader._parse_kg_packet(line)
    
    sample = reader.get_latest()
    assert sample is not None
    assert sample.timestamp_ms == 54321
    assert sample.direct_angle == 32.7
    assert np.allclose(sample.q_thigh, [0.985, 0.120, 0.080, 0.065])
    assert np.allclose(sample.q_shank, [0.890, 0.350, 0.220, 0.180])
    assert sample.fsr_raw == 2048
    assert sample.is_live_sensor is True
    assert sample.is_thigh_live is True
    assert sample.is_shank_live is True


def _parse_kg_ready_handshake():
    reader = KneeGuardSerialReader(mock_mode=True)
    assert reader.ready_received is False

    # Both sensors online
    reader._parse_kg_ready("$KG_READY,Thigh: ONLINE [0x29], Shank: ONLINE [0x4A]")
    assert reader.ready_received is True
    assert reader.thigh_online is True
    assert reader.shank_online is True

    # Shank offline fallback scenario
    reader._parse_kg_ready("$KG_READY,Thigh: ONLINE [0x29], Shank: OFFLINE")
    assert reader.thigh_online is True
    assert reader.shank_online is False

    # Thigh offline scenario
    reader._parse_kg_ready("$KG_READY,Thigh: OFFLINE, Shank: ONLINE [0x4A]")
    assert reader.thigh_online is False
    assert reader.shank_online is True


def _imu_liveness_hysteresis_ignores_transient_drops():
    """Verify that a single-frame dropped packet or identity reset doesn't flip status to offline."""
    reader = KneeGuardSerialReader(mock_mode=True, liveness_timeout_sec=0.400)

    # 1. Establish online status
    valid_line = "$KG,1000,25.0,0.924,0.383,0.0,0.0,0.707,0.707,0.0,0.0,600"
    reader._parse_kg_packet(valid_line)
    s = reader.get_latest()
    assert s.is_live_sensor is True
    assert s.is_thigh_live is True
    assert s.is_shank_live is True

    # 2. Transient drop / hiccup (single frame sends [1, 0, 0, 0] for thigh)
    hiccup_line = "$KG,1020,25.0,1.0,0.0,0.0,0.0,0.707,0.707,0.0,0.0,600"
    reader._parse_kg_packet(hiccup_line)
    s = reader.get_latest()

    # Hysteresis prevents sensor from flipping to offline on transient hiccup
    assert s.is_live_sensor is True
    assert s.is_thigh_live is True
    # Last known orientation is preserved across transient hiccup
    assert np.allclose(s.q_thigh, [0.924, 0.383, 0.0, 0.0])


def _imu_liveness_timeout_transitions_offline():
    """Verify that after > 400ms without valid packets, sensor is marked offline."""
    reader = KneeGuardSerialReader(mock_mode=True, liveness_timeout_sec=0.080)

    # Establish online
    valid_line = "$KG,2000,10.0,0.95,0.31,0.0,0.0,0.90,0.43,0.0,0.0,700"
    reader._parse_kg_packet(valid_line)
    assert reader.get_latest().is_live_sensor is True

    # Wait beyond the 80ms timeout
    time.sleep(0.100)

    # Now get_latest should reflect that sensor is timed out / offline
    s = reader.get_latest()
    assert s.is_thigh_live is False
    assert s.is_shank_live is False
    assert s.is_live_sensor is False


def _fsr_deadband_and_filtering():
    """Verify that unweighted FSR noise below 5% is rejected to 0.0% and scales smoothly."""
    tare = 1500
    full_scale = 4095

    # 1. Baseline tare or below -> exactly 0.0%
    assert raw_to_load_percent(1400, tare=tare, full_scale=full_scale) == 0.0
    assert raw_to_load_percent(1500, tare=tare, full_scale=full_scale) == 0.0

    # 2. Fluctuations under 5% of dynamic range (tare + 5% * 2595 = ~1629)
    # 1550 is ~1.9% -> should be rejected by 5% deadband floor to 0.0%
    assert raw_to_load_percent(1550, tare=tare, full_scale=full_scale) == 0.0
    # 1600 is ~3.8% -> should be rejected to 0.0%
    assert raw_to_load_percent(1600, tare=tare, full_scale=full_scale) == 0.0

    # 3. Legitimate press above 5% deadband scales smoothly
    load_val = raw_to_load_percent(2000, tare=tare, full_scale=full_scale)
    assert 10.0 < load_val < 25.0

    # 4. Full load
    assert raw_to_load_percent(4095, tare=tare, full_scale=full_scale) == 100.0
    assert raw_to_load_percent(4500, tare=tare, full_scale=full_scale) == 100.0

    # 5. FootLoadFilter EMA smoothing
    fsr_filter = FootLoadFilter(alpha=0.25, tare=tare, full_scale=full_scale, deadband_pct=5.0)

    # Initial zero reading
    assert fsr_filter.filter_raw(1520) == 0.0

    # Step increase to 2800
    filtered_1 = fsr_filter.filter_raw(2800)
    filtered_2 = fsr_filter.filter_raw(2800)
    assert 0.0 < filtered_1 < filtered_2

    # Drop back to unweighted
    for _ in range(30):
        val = fsr_filter.filter_raw(1500)
    assert val == 0.0



def test_packet_parsing():
    _parse_kg_packet_v2()
    _parse_kg_packet_v1_fallback()
    _malformed_packet_handling()
    _bridge_exact_telemetry_stream()
    _parse_kg_ready_handshake()


def test_sensor_liveness():
    _is_live_sensor_detection()
    _per_sensor_live_and_stuck_detection()
    _imu_liveness_hysteresis_ignores_transient_drops()
    _imu_liveness_timeout_transitions_offline()


def test_drain_new_returns_each_sample_once_in_order():
    """The main loop must filter EVERY 50 Hz sample once, not only the latest one."""
    line = "$KG,12000,0.980,0.100,0.050,0.020,0.870,0.350,0.200,0.100,2100"
    r = KneeGuardSerialReader(mock_mode=False)
    r._parse_kg_packet(line)
    r._parse_kg_packet(line.replace("12000", "12020"))
    assert [s.timestamp_ms for s in r.drain_new()] == [12000, 12020]
    assert r.drain_new() == []  # not given again


def _mock_motion_follows_prescription(monkeypatch):
    """--mock must make reps that can PASS with the current config (not a fixed 0-85 deg)."""
    import kneeguard.serial_reader as sr
    from kneeguard.calibration import load_percent_to_raw
    lo_raw = load_percent_to_raw(14.0, tare=0, full_scale=3500, deadband_pct=5.0)
    hi_raw = load_percent_to_raw(42.0, tare=0, full_scale=3500, deadband_pct=5.0)
    assert raw_to_load_percent(hi_raw, 0, 3500, 5.0) == pytest.approx(42.0, abs=0.5)

    r = KneeGuardSerialReader(mock_mode=True, mock_angle_range=(70.0, 105.0), mock_fsr_range=(lo_raw, hi_raw))
    angles, loads = [], []
    for k in range(400):  # 8 s at 50 Hz = 2 full cycles
        monkeypatch.setattr(sr.time, "time", lambda k=k: 1000.0 + k * 0.02)
        r._generate_mock_sample()
        angles.append(r.latest_sample.direct_angle)
        loads.append(raw_to_load_percent(r.latest_sample.fsr_raw, 0, 3500, 5.0))
    assert min(angles) == pytest.approx(70.0, abs=1.0)
    assert max(angles) == pytest.approx(105.0, abs=1.0)
    assert max(loads) <= 42.5


def test_foot_load_and_mock_motion(monkeypatch):
    _fsr_deadband_and_filtering()
    _mock_motion_follows_prescription(monkeypatch)

