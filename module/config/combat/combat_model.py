import typing as t

import alasio.config.alasio.group_export as a
import msgspec as m
import typing_extensions as e


# This file was auto-generated, do not modify it manually. To generate:
# ``` python -m module.config.gen ```

LITERAL_Dungeon_Stage = t.Literal[
    'auto', 'DailyDungeon_101', 'DailyDungeon_102', 'DailyDungeon_103', 'DailyDungeon_201', 'DailyDungeon_203',
    'DailyDungeon_205', 'DailyDungeon_202', 'DailyDungeon_204', 'DailyDungeon_206', 'DailyDungeon_207',
    'DailyDungeon_301', 'DailyDungeon_302', 'DailyDungeon_305', 'DailyDungeon_306', 'DailyDungeon_310',
    'DailyDungeon_303', 'DailyDungeon_304', 'DailyDungeon_307', 'DailyDungeon_308', 'DailyDungeon_309',
]
LITERAL_Dungeon_Difficulty = t.Literal['highest', 'I', 'II', 'III', 'IV', 'V', 'VI']
LITERAL_Dungeon_ChestMultiplier = t.Literal[1, 2, 3]
LITERAL_Dungeon_ActiveSlot = t.Literal[0, 1, 2, 3]
LITERAL_Dungeon_FallbackStage = t.Literal[
    'next', 'none', 'DailyDungeon_101', 'DailyDungeon_102', 'DailyDungeon_103', 'DailyDungeon_201', 'DailyDungeon_203',
    'DailyDungeon_205', 'DailyDungeon_202', 'DailyDungeon_204', 'DailyDungeon_206', 'DailyDungeon_207',
    'DailyDungeon_301', 'DailyDungeon_302', 'DailyDungeon_305', 'DailyDungeon_306', 'DailyDungeon_310',
    'DailyDungeon_303', 'DailyDungeon_304', 'DailyDungeon_307', 'DailyDungeon_308', 'DailyDungeon_309',
]
LITERAL_Dungeon_WeeklyWeapon = t.Literal[
    'none', 'DailyDungeon_301', 'DailyDungeon_302', 'DailyDungeon_305', 'DailyDungeon_306', 'DailyDungeon_310',
    'DailyDungeon_303', 'DailyDungeon_304', 'DailyDungeon_307', 'DailyDungeon_308', 'DailyDungeon_309',
]
LITERAL_Dungeon_WeeklyMaterial = t.Literal['none', 'DailyDungeon_101', 'DailyDungeon_102', 'DailyDungeon_103']
LITERAL_Dungeon_WeeklyMainQuest = t.Literal[
    'none', '1-1', '1-2', '1-3', '1-4', '1-5', '1-6', '1-7', '1-8', '2-1', '2-2', '2-3', '2-4', '2-5', '2-6', '2-7',
    '3-1', '3-2', '3-3', '3-4', '3-5', '3-6', '3-7', '4-1', '4-2', '4-3', '4-4', '4-5', '4-6', '4-7', '4-8', '4-9',
    '4-10',
]


class Dungeon(a.GroupBase):
    Stage: LITERAL_Dungeon_Stage = 'auto'
    Difficulty: LITERAL_Dungeon_Difficulty = 'highest'
    StaminaReserve: e.Annotated[int, m.Meta(ge=0, le=300)] = 0
    MaxRuns: e.Annotated[int, m.Meta(ge=0, le=99)] = 0
    ChestMultiplier: LITERAL_Dungeon_ChestMultiplier = 3
    ActiveSlot: LITERAL_Dungeon_ActiveSlot = 1
    Fallback: bool = True
    FallbackLosses: e.Annotated[int, m.Meta(ge=1, le=10)] = 2
    FallbackStage: LITERAL_Dungeon_FallbackStage = 'next'
    WeeklyRuns: e.Annotated[int, m.Meta(ge=0, le=20)] = 5
    WeeklyWeapon: LITERAL_Dungeon_WeeklyWeapon = 'DailyDungeon_301'
    WeeklyMaterial: LITERAL_Dungeon_WeeklyMaterial = 'DailyDungeon_102'
    WeeklyMainQuest: LITERAL_Dungeon_WeeklyMainQuest = '1-1'


LITERAL_StaminaPotion_Expiring = t.Literal['do_not_use', 'before_expire', 'when_short']
LITERAL_StaminaPotion_Normal = t.Literal['do_not_use', 'when_short']


class StaminaPotion(a.GroupBase):
    Expiring: LITERAL_StaminaPotion_Expiring = 'before_expire'
    ExpireHours: e.Annotated[int, m.Meta(ge=1, le=720)] = 24
    Normal: LITERAL_StaminaPotion_Normal = 'do_not_use'
    NormalReserve: e.Annotated[int, m.Meta(ge=0, le=9999)] = 5
    DailyLimit: e.Annotated[int, m.Meta(ge=0, le=99)] = 0


LITERAL_PotionUsedToday_ServerUpdate = t.Literal['04:00']


class PotionUsedToday(a.DashboardAmount):
    ServerUpdate: LITERAL_PotionUsedToday_ServerUpdate = '04:00'


class DungeonRunsToday(a.DashboardAmount):
    ServerUpdate: LITERAL_PotionUsedToday_ServerUpdate = '04:00'


class DungeonLossesToday(a.DashboardAmount):
    ServerUpdate: LITERAL_PotionUsedToday_ServerUpdate = '04:00'


class DungeonWeeklyLosses(a.DashboardAmount):
    ServerUpdate: LITERAL_PotionUsedToday_ServerUpdate = '04:00'


LITERAL_DungeonWeekWeapon_ServerUpdate = t.Literal['weekday1-04:00']


class DungeonWeekWeapon(a.DashboardAmount):
    ServerUpdate: LITERAL_DungeonWeekWeapon_ServerUpdate = 'weekday1-04:00'


class MainQuestWeek(a.DashboardAmount):
    ServerUpdate: LITERAL_DungeonWeekWeapon_ServerUpdate = 'weekday1-04:00'


class DungeonWeekMaterial(a.DashboardAmount):
    ServerUpdate: LITERAL_DungeonWeekWeapon_ServerUpdate = 'weekday1-04:00'


class SchedulerWeekly(a.Future1weekMixin, a.Scheduler):
    ServerUpdate: LITERAL_DungeonWeekWeapon_ServerUpdate = 'weekday1-04:00'


LITERAL_Weekly_Boss = t.Literal['WeeklyBoss_1', 'WeeklyBoss_2', 'WeeklyBoss_3']


class Weekly(a.GroupBase):
    Boss: LITERAL_Weekly_Boss = 'WeeklyBoss_1'
    Difficulty: LITERAL_Dungeon_Difficulty = 'I'


LITERAL_Crisis_Stage = t.Literal[
    'CrisisStage_10101', 'CrisisStage_10102', 'CrisisStage_20101', 'CrisisStage_30101',
    'CrisisStage_10201', 'CrisisStage_10202', 'CrisisStage_20201', 'CrisisStage_30201',
    'CrisisStage_10302', 'CrisisStage_10305', 'CrisisStage_10301', 'CrisisStage_10303', 'CrisisStage_10304',
    'CrisisStage_20301', 'CrisisStage_30301',
    'CrisisStage_10402', 'CrisisStage_10405', 'CrisisStage_10401', 'CrisisStage_10403', 'CrisisStage_10404',
    'CrisisStage_20401', 'CrisisStage_30401',
    'CrisisStage_10501', 'CrisisStage_10502', 'CrisisStage_10503', 'CrisisStage_10504', 'CrisisStage_10505',
    'CrisisStage_10506', 'CrisisStage_10507', 'CrisisStage_10508', 'CrisisStage_10509', 'CrisisStage_10510',
    'CrisisStage_20501', 'CrisisStage_30501',
    'CrisisStage_10601', 'CrisisStage_10602', 'CrisisStage_10603', 'CrisisStage_10604', 'CrisisStage_10605',
    'CrisisStage_10606', 'CrisisStage_10607', 'CrisisStage_10608', 'CrisisStage_10609', 'CrisisStage_10610',
    'CrisisStage_20601', 'CrisisStage_30601',
]


class Crisis(a.GroupBase):
    Stage: LITERAL_Crisis_Stage = 'CrisisStage_10201'
    Runs: e.Annotated[int, m.Meta(ge=0, le=10)] = 1


class CrisisRunsToday(a.DashboardAmount):
    ServerUpdate: LITERAL_PotionUsedToday_ServerUpdate = '04:00'


LITERAL_Abyss_Preset = t.Literal[1, 2, 3, 4]


class Abyss(a.GroupBase):
    Preset: LITERAL_Abyss_Preset = 1
    SecondPreset: LITERAL_Abyss_Preset = 2
    Misses: str = ''


class AbyssStars(a.DashboardTotal):
    Value: e.Annotated[int, m.Meta(ge=0, le=21)] = 0


class AbyssRetriesToday(a.DashboardAmount):
    ServerUpdate: LITERAL_PotionUsedToday_ServerUpdate = '04:00'


class AbyssLossesToday(a.DashboardAmount):
    ServerUpdate: LITERAL_PotionUsedToday_ServerUpdate = '04:00'


LITERAL_WorldFight_Planes = t.Literal['MapPlane_100000', 'MapPlane_101000']
LITERAL_WorldFight_CatchCard = t.Literal['boss', 'purple', 'gold', 'cheapest']
LITERAL_WorldFight_ShinyBossAction = t.Literal['abort', 'starlink_only']


class WorldFight(a.GroupBase):
    Planes: t.Tuple[LITERAL_WorldFight_Planes, ...] = ('MapPlane_100000', 'MapPlane_101000')
    Count: e.Annotated[int, m.Meta(ge=0, le=999)] = 0
    CatchBoss: bool = False
    CatchCard: LITERAL_WorldFight_CatchCard = 'boss'
    CardReserve: e.Annotated[int, m.Meta(ge=0, le=9999)] = 5
    MaxThrows: e.Annotated[int, m.Meta(ge=1, le=20)] = 5
    ShinyBossAction: LITERAL_WorldFight_ShinyBossAction = 'abort'


class WorldFightToday(a.DashboardAmount):
    ServerUpdate: LITERAL_PotionUsedToday_ServerUpdate = '04:00'
