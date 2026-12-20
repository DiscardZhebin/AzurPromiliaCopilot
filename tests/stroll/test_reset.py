from module.config.config_file import ConfigFile
from tasks.stroll.census import Census
from tasks.stroll.progress import StrollProgress
from tasks.stroll.reset import reset_stroll_files


def test_reset_clears_route_and_kibo_but_keeps_teleports_and_chests(tmp_path):
    progress = StrollProgress(ConfigFile('test', 'stroll', folder=str(tmp_path)))
    progress.start(100., True, now=1000)
    progress.plane(100000)['done'] = 17
    progress.activated.add(42)
    progress.locked[7] = 9999999999
    progress.save()

    census = Census(ConfigFile('test', 'census', folder=str(tmp_path)))
    census.add(100000, 'rare_kibo', (182., 551.), now=2000)
    census.add(100000, 'special_kibo', (10., 20.), now=2000)
    census.add(100000, 'chest', (1., 2.), now=2000, ref=9)
    census.mark_first_wave_done(now=2000)
    census.save()

    done = reset_stroll_files(progress, census)
    assert done == {'planes': 1, 'kibo': 2}

    again = StrollProgress(ConfigFile('test', 'stroll', folder=str(tmp_path)))
    assert not again.running
    assert again.planes == {}
    assert 42 in again.activated
    assert again.locked[7] == 9999999999

    kept = Census(ConfigFile('test', 'census', folder=str(tmp_path)))
    assert kept.rows(100000, 'rare_kibo') == []
    assert kept.rows(100000, 'special_kibo') == []
    assert len(kept.rows(100000, 'chest')) == 1
    assert kept.first_wave_date == ''
    assert kept.first_wave_at == 0
