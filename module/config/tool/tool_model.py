import typing as t

import alasio.config.alasio.group_export as a
import msgspec as m
import typing_extensions as e


# This file was auto-generated, do not modify it manually. To generate:
# ``` python -m module.config.gen ```

class GameSettings(a.GroupBase):
    AutoCalibrate: bool = True
    DisableBossIntro: bool = True
    LockMinimapDirection: bool = True
    HideDamageNumbers: bool = False


LITERAL_PresetApply_Profile = t.Literal['casual', 'full_auto', 'shiny_hunter']


class PresetApply(a.GroupBase):
    Profile: LITERAL_PresetApply_Profile = 'casual'
    DryRun: bool = False


LITERAL_Stroll_Maps = t.Literal['all', 'MapPlane_100000', 'MapPlane_101000', 'MapPlane_200000']


class Stroll(a.GroupBase):
    Maps: LITERAL_Stroll_Maps = 'all'
    Radius: e.Annotated[int, m.Meta(ge=50, le=150)] = 100
    Scan: bool = True
    Census: bool = True
    RadarRefresh: bool = False
    RareScan: bool = False
    ResetProgress: bool = False

    def post_edit(self, old: e.Self, edits):
        if not edits.get('ResetProgress'):
            return
        self.ResetProgress = False
        from tasks.stroll.reset import reset_stroll_for_edit
        reset_stroll_for_edit()
