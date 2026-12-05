"""NTNU-HARChildren: activity recognition in typically developing children and children with cerebral palsy.

Tørring et al., 2024. A sibling of HARTH and HAR70+: one CSV per child with lower-back and thigh
Axivity AX3 acceleration (in g) and frame-by-frame video annotations, published at 50 Hz on DataverseNO.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from har_datasets.core.info import DatasetInfo, RemoteFile, imu
from har_datasets.datasets.base import DatasetBuilder, RawSession
from har_datasets.datasets.catalogue import _ntnu
from har_datasets.datasets.registry import register
from har_datasets.logging import logger

_API = "https://dataverse.no/api/access/datafile/"


def _file(file_id: int, filename: str, sha256: str) -> RemoteFile:
    """A per-subject CSV served by the DataverseNO access API."""
    return RemoteFile(url=f"{_API}{file_id}", filename=filename, sha256=sha256)


def _group(subject: str) -> str:
    """``cp`` for children with cerebral palsy (files 001-016), else ``td`` (typically developing)."""
    return "cp" if subject.startswith("0") else "td"


INFO = DatasetInfo(
    name="ntnu_har_children",
    title=(
        "NTNU-HARChildren for the Validation of HAR-models for typically developing children and children "
        "with Cerebral Palsy"
    ),
    authors="Tørring et al.",
    year=2024,
    homepage="https://doi.org/10.18710/EPCXCC",
    paper="https://doi.org/10.1371/journal.pone.0308853",
    citation=(
        "@article{torring2024children, title={Validation of two novel human activity recognition models for "
        "typically developing children and children with Cerebral Palsy}, author={T{\\o}rring, Marte Fossflaten "
        "and Logacjov, Aleksej and Br{\\ae}ndvik, Siri Merete and Ustad, Astrid and Roeleveld, Karin and Bardal, "
        "Ellen Marie}, journal={PLOS ONE}, volume={19}, number={9}, pages={e0308853}, year={2024}, "
        "doi={10.1371/journal.pone.0308853}}"
    ),
    license="CC0 1.0",
    fs=_ntnu.FS,
    n_subjects=78,
    channels=(*imu("lower_back", modalities=("acc",)), *imu("thigh", modalities=("acc",))),
    labels={
        "1": "walking",
        "2": "running",
        "3": "shuffling",
        "4": "stairs_up",
        "5": "stairs_down",
        "6": "standing",
        "7": "sitting",
        "8": "lying",
        "9": "transition",
        "10": "bending",
        "13": "cycling",
        "14": "cycling_standing",
        "20": "jumping",
    },
    files=(
        _file(214112, "001.csv", "5cf2ef59ff3cf37ed5a66d57b972074e60e4e1f4db08b9498b87426db76b784e"),
        _file(214111, "002.csv", "7670ccf8cd1361d89ad2fa257f1e18bdf8060627a0123fcf14781527dfe0d86d"),
        _file(214113, "003.csv", "e0559b2048afe864c29fc3d156c4467c2781e5a0fd26609992bc4cb0a52e25ee"),
        _file(214114, "004.csv", "e72b2b523eea4f2e333213333ab11670e303152ec7c5ae1e61d640c760319566"),
        _file(214110, "005.csv", "1dd92c77e5be5f93f9336ab00693a14ec4a1be687c8d1a6661cd59578f67ce59"),
        _file(214118, "006.csv", "9d7807b1dfe1c0b9bde693450c59693bf17e8ce2124cb96dbf96f907aa6a05ad"),
        _file(214119, "007.csv", "3d526c1e87bf43506f563bc4c06eb4ff8fc65718920ac03a45169caf5b88d8a0"),
        _file(214117, "008.csv", "1d5c422805d3123e6b25ae89ef2d790b11d5ef245f690dc50d647efe78638f4d"),
        _file(214115, "009.csv", "1e0142b4fd363c34e5a0d9439cfe1fd004f6838dddc7244c98465cae5e8b284e"),
        _file(214116, "010.csv", "52f320b1415f1c018c249c925ef9312bf0d3e8a52b9e4c2cbad7eb642a5b9d35"),
        _file(214126, "011.csv", "bf36f5c2f0b2280fa45a52f34cda5677b017bcb1eef3dc8d142b3632ee5a110e"),
        _file(214120, "012.csv", "0c5548c1787b3b546203f4164200da363dd9fd973d0e9cf12b31876acbe2d2a2"),
        _file(214124, "013.csv", "9397feff8d22640d0e703da270c7c07ab77247dfcec6ad87742045493ed48101"),
        _file(214121, "014.csv", "37b7c632d27ea1f4039de08ef726a412c123cc0cef12dd13a6a00060a04d0e0a"),
        _file(214123, "015.csv", "43c03400c3acf842f73ac283479d064c8e73bc1145837ba6018583e274e153f1"),
        _file(214127, "016.csv", "82eeedab3a1b655e9b1685cd8bc49a92418176f7d9c527a8412c7e813e44425a"),
        _file(214122, "101.csv", "94786f8fbd0826100d13862e6c9032f072d4abc52f81930cf5e1460dd0ed8118"),
        _file(214125, "102.csv", "2241b662bb04594bd16457f52174b4483d2adab7f9cbc2d29f21984b0113bf2c"),
        _file(214128, "103.csv", "c35693602529daf3a08d9aa59f0b47b4b7a44e51fed71204155cbe1f439fdb2e"),
        _file(214138, "105.csv", "24ed4379c22b69784225a0e159265743b5bb997335fd1d6659111aeca0ed2b3e"),
        _file(214137, "106.csv", "23844b0fc60a6ca9cccce18a42e02d4942e4b3d2a05c27acf147c632e65e1891"),
        _file(214140, "107.csv", "8b45f5ffd1700daebefd9a65bf3218c019b120cb251dab5a4fcb886b8d6a80b9"),
        _file(214131, "111.csv", "978531e5dd96d0694d73777e131f8a0437685e0da04884a1f249a0af666ce747"),
        _file(214141, "112.csv", "0877906c7fcc0baebd0e43809302e57071d3d28736f4045f8b746915a19e75b1"),
        _file(214135, "113.csv", "0ea72322a180aa03c76a5a6821b7be8ac85b532d53233496813b62bbe52ac236"),
        _file(214136, "114.csv", "5352ef29b9a4eb09681e0e26c70eea73a570b74cca6f17cc9627b9da8efdf5dd"),
        _file(214132, "115.csv", "60e37fb2ddadc8916dc5eea5edaab24a00c320fe3f629526c734849b1e58f511"),
        _file(214129, "116.csv", "6a5f556cec3afddde4a65a282bf85ce90e37246e5b9e37e74ab739b4c5d25410"),
        _file(214139, "117.csv", "46f22b4bbde542f6fdad645cb85aa425a4cf56f59d0d1532c5183df91b7a2e2e"),
        _file(214130, "118.csv", "3aa4a6f3ab80b6a0711f4a548d133cf7528f39ff8b1ab0e5cf2524ed944daf58"),
        _file(214133, "119.csv", "9c32cf610ad1d26e6b7eafe067798b2e0d37ebf955bfc3873f91ec7d42f9bc71"),
        _file(214134, "120.csv", "4fb6888e4340bdc4da604a437492a640d47f34fd33158936810fbdf08af74dd6"),
        _file(214155, "PM01.csv", "3a39c1255d2afaa033495bd42089162ae5507aa94bf9c5a8f90ef65b6fcdc616"),
        _file(214145, "PM02.csv", "d37ea197a936c3e1ab95f21755b8d8b822160ffddbd9ef93bb29fb7f48a83bfb"),
        _file(214154, "PM03.csv", "44e8326f4998be42c79b060fd213411a849a7ab7ea15ad03fc01c08c60a522c7"),
        _file(214148, "PM04.csv", "6309f78904c5da54be2f70c232e7068e7a61333061a28741e6d1557810c26c19"),
        _file(214156, "PM05.csv", "b6d96009b71f7657be24bfcc8cab27a12de29ca1578d9477f569d93c5e3767e5"),
        _file(214151, "PM06.csv", "f4d82db2e7c3883e27fe8e4920c9dfdfb319b3125582be6bee9919977cf25ad2"),
        _file(214142, "PM07.csv", "77aaaa337502739df844d9594c4f9eed697d4df9e840293014e0b311c9e77bbb"),
        _file(214146, "PM08.csv", "094cec8608a6953978d3a89a1e30e14353e60969568b319fe82b8f75b6ca1e39"),
        _file(214143, "PM09.csv", "10a662cf4388de8a3a544fcfe62ef63b4ba439244b6077fd7e1ce72e378bfbfa"),
        _file(214144, "PM11.csv", "50bb63d77a5a742b66b3a4d3d311c63e917ae609bc10f3f17dfdf346a57cd543"),
        _file(214150, "PM12.csv", "3d56b86f92b8b56b956c47eba80ba9a84c4b51c9db6072ee92acf74b07528876"),
        _file(214153, "PM13.csv", "4fed912f576204a15c58669126006c27fdbe2a78cb344392380946906a8fb2da"),
        _file(214147, "PM14.csv", "a3aa16e97f9669c57d32d8a95927afbf61a5b9df0547a31d2651c6da436e50bc"),
        _file(214149, "PM15.csv", "45a10159e2e09f72c5a6a7796100b9b3f7417bf05621e8a6d97f02abf868340e"),
        _file(214152, "PM16.csv", "7506bd3dcb37eced266c76c8ade7e4072dabf10822b060509a8d3d0d70eabacc"),
        _file(214173, "TD01.csv", "6b28faed59f5b40bf91e02a85525d8eb3f0be6afd08622aa3240f2503f35e6f4"),
        _file(214176, "TD02.csv", "fe97c1d71c15b23a2bb904928d90b6520f6fce9227a05be7acd529c08ba208bf"),
        _file(214166, "TD03.csv", "128a5114d8b498008977f381a95e3aa6ff431dbdd6447116886f967a82f30a99"),
        _file(214167, "TD04.csv", "46dfe40ac87ade897fc8d181c37c8eb613d280ff91de1504b4510ed882460268"),
        _file(214169, "TD05.csv", "254bb90d2aff5badc8480a671146cd19651f6eea0d5f5c420f28d0ba1000b3cf"),
        _file(214180, "TD06.csv", "6e9f700ec71ddb38e47bbe5c1c85871d31d83723bb56b327ef0a617aa7d94d98"),
        _file(214187, "TD07.csv", "afa9d7aeff8f5f30d01ee5a7067daf2fa13fe9960f8d800e1d9f55d6b8443906"),
        _file(214162, "TD08.csv", "d8baecb84f4f699b04cc7e181a50e7131df01bf0454808922afd421ad5aefa48"),
        _file(214157, "TD09.csv", "ead8251483eff6128de200f2fe6c2c5dc8aa4725c1ef905fab599cef54d6510d"),
        _file(214174, "TD10.csv", "e9394730d0851938dfe109ed8426516f80f9c3321f7ccf49a3e7dd61c1f78e1a"),
        _file(214177, "TD11.csv", "74bf5392eb867faad23b95eb50c98bc82996da3332cf959a67acf579b2dac634"),
        _file(214183, "TD12.csv", "78ce0b0744eb32686edefcb65ab8adc2f92a8f5d9eda215fd673d87d671468ad"),
        _file(214164, "TD13.csv", "c19d9e2708afda215ed1717b39a186fa6df2c970e8e52447e14845339a1228ba"),
        _file(214161, "TD14.csv", "25b8c5f178ac2e04baf6652844a5415da9e7ad51e32a8fa612ee4099904a3820"),
        _file(214165, "TD15.csv", "6e072d00708a9ed200f3e98c10e18aecd9e332c6f76ef3463657af12134fff33"),
        _file(214182, "TD16.csv", "388f4acfb4332020c054d3a1dba39e733995d437edc61d3cd9c382f46ed80e09"),
        _file(214172, "TD18.csv", "bb7712bbb8b3ddddb33f46b3a16a1eabe1a86b036329d988d2acb8a72bd3873a"),
        _file(214175, "TD22.csv", "73f2a060701ce431188bccc6f79bac95b882c564e3984d14d88355e5298a033d"),
        _file(214184, "TD23.csv", "4c56e93c9507a5e648bca720162a993bfba84a14e76f8ee044de57b931db9341"),
        _file(214160, "TD24.csv", "c43af5a20bca283e9e08c11841ea3069ac7871b191123c81147bd97a980d6eea"),
        _file(214163, "TD26.csv", "b71e00fe56d5d6de76047a9e02a8147ec60a75ab5690c8a3ba7753086e6afae3"),
        _file(214170, "TD27.csv", "7f7b08b35b56e503d77f1fa9037080377ee4c9625e97c6ea4103f784d9eb665e"),
        _file(214178, "TD28.csv", "931bc816aa4974a4e725b7b294fb82fe3c910ea4887f636c5039250e338e2b3b"),
        _file(214186, "TD29.csv", "3dc449fd97e0041dc7da245533a95d171eab7740f3d78b9ce8bdd15021a9f009"),
        _file(214158, "TD30.csv", "029554a0142d9c2628bac3fef760713687b4e4282245512f4c3b23377b69a503"),
        _file(214179, "TD31.csv", "90ba7779bc3efe7bb776d81646d51824e4d4e0b7796d9bd2fb8221b73bf3782e"),
        _file(214159, "TD32.csv", "5ec76dd3ab9e7fb96d7085abb69a560c48c5c2e699a1d948737f4f9f8f30772a"),
        _file(214181, "TD39.csv", "5db17c527b7d5c18b696a66afd5fd5c05ffa7bab15fa000117eeea04aab6876d"),
        _file(214168, "TD40.csv", "ce096310b5ae9cf8f11c8e30bb2bb97f112d7399715e86e96de35da053af9abe"),
        _file(214171, "TD46.csv", "7566b72f39fcaadec18476e5a19f8ca8c3480af43f8d138cd8e2dfbd0be67a2c"),
        _file(214185, "TD48.csv", "2dc7f1dc77adf2b261cc2225a5a04374b773cfdeb0f300e00f4c9e1853a2d0d1"),
    ),
    description=(
        "79 children (63 typically developing, 6-15 years; 16 with cerebral palsy, GMFCS I-II, 8-17 years) "
        "doing standardised semi-structured activities and free play in a lab, gym and outdoors, alone or in "
        "groups, in Trondheim (2016-2019). Two Axivity AX3 tri-axial accelerometers (+-8 g) on the lower back "
        "(about L3) and the anterior thigh, annotated frame by frame from 60 fps GoPro video in ANVIL into 13 "
        "classes (walking, running, shuffling, stairs up/down, standing, sitting, lying, transition, bending, "
        "sit/stand cycling, jumping). Published at 50 Hz."
    ),
    notes=(
        "Acceleration converted from g to m/s^2. "
        + _ntnu.AXES_NOTE
        + " The thigh sensor side is not documented for typically developing children; for children with CP "
        "it is on the least affected side, so the placement is recorded as plain ``thigh``. "
        "Thigh orientation is not consistent: while sitting, thigh z is about +8 to +9.5 m/s^2 for most files "
        "but about -7 to -9.5 m/s^2 for 008-016 and TD06 (sensor rotated 180 degrees about x, likely mounted on "
        "the other leg), and TD27 is upside down (thigh x about +9.4 m/s^2 when standing); as in HARTH, axes are "
        "left as published. Static acceleration norms are about 9.8 m/s^2 for both sensors. "
        + _ntnu.SESSION_NOTE
        + " Sampling: the sensors recorded at 100 or 200 Hz (TD) and 100 Hz (CP), but every published CSV was "
        "already downsampled to 50 Hz by the authors (verified: median step 20 ms in all 78 files), so the "
        "only resampling is the 50 Hz grid alignment above, which removes sub-millisecond timestamp jitter. "
        "Groups (session meta ``group``): the README says files 001-120 are children with CP, but the "
        "authors' TD-only training config (github.com/ntnu-ai-lab/harth-ml-experiments, TD_kids_xgb_*) lists "
        "101-120, PM01-16 and TD01-48 as typically developing, and the per-group durations match the paper "
        "(001-016 = 866 min vs 827 min CP; the rest = 3037 min vs 2998 min TD), so 001-016 are ``cp`` and "
        "all others ``td``. Files 011-016 look like the CP free-play recordings (184 min vs 180 min in the "
        "paper), possibly of children also in 001-010; subject identities across files are not documented, so "
        "each file is treated as one subject. 78 files are published for the 79 children (PM10 is missing), "
        "so the dataset has 62 TD and 16 CP subjects. Several TD files (TD01-TD14) join recordings made days "
        "or weeks apart; they are split into separate sessions at the gaps. Timestamps are kept only as "
        "relative offsets. Label 9 (transition) is kept as the generic ``transition`` activity; the authors "
        "drop it from training and, for evaluation, merge shuffling and bending into standing, stairs into "
        "walking and both cycling classes into cycling. Bending (10) maps to the new ``bending`` activity "
        "(standing group, as in the paper). No unlabelled samples. The DataverseNO gateway rate-limits bursts "
        "of downloads (HTTP 403 HTML pages, caught by the checksum); retry after a minute if that happens."
    ),
)


@register
class NTNUHARChildren(DatasetBuilder):
    """NTNU-HARChildren builder: one CSV per child, split into gap-free 50 Hz sessions tagged with CP status."""

    info = INFO

    def generate_sessions(self, root: Path) -> Iterator[RawSession]:
        """Yield the sessions of every subject file under ``root``, with ``group`` (cp/td) in the meta."""
        paths = sorted(p for p in root.rglob("*.csv") if not p.name.startswith("."))
        for i, f in enumerate(paths, 1):
            logger.debug("ntnu_har_children: reading {} ({}/{})", f.name, i, len(paths))
            group = _group(f.stem)
            for s in _ntnu.sessions(f, subject=f.stem):
                s.meta["group"] = group
                yield s
