"""
One thread's memory for every engine, kept from pair to pair: an `Aligner`'s, a batch worker's and a C aligner's.

Each engine owns the memory it reuses (`gap_affine.WavefrontSpace`, `edit_distance.EditSpace`, `ksw_ties.TieBuffers`);
this module, above them all, holds them together, so no engine has to know the others'.
"""

from .edit_distance import EditSpace
from .errors import AlignmentError
from .gap_affine import WavefrontSpace
from .penalties import Penalties
from .ksw_ties import TieBuffers
from .modes import Costs


struct SeededSpace(Movable):
    """Reusable chaining scratch buffers for `align_seeded`, keeping capacity across calls."""

    var q_keys: List[Int]
    var uniq_q: List[Int]
    var q_end_rank: List[Int]
    var r_keys: List[Int]
    var bit_score: List[Int]
    var bit_idx: List[Int]
    var dp: List[Int]
    var pred: List[Int]
    var rev_idx: List[Int]
    var q_pairs: List[Tuple[Int, Int]]
    var r_pairs: List[Tuple[Int, Int]]

    def __init__(out self):
        """Nothing built yet: the first seeded call builds what it needs."""
        self.q_keys = List[Int]()
        self.uniq_q = List[Int]()
        self.q_end_rank = List[Int]()
        self.r_keys = List[Int]()
        self.bit_score = List[Int]()
        self.bit_idx = List[Int]()
        self.dp = List[Int]()
        self.pred = List[Int]()
        self.rev_idx = List[Int]()
        self.q_pairs = List[Tuple[Int, Int]]()
        self.r_pairs = List[Tuple[Int, Int]]()


struct SearchSpace(Movable):
    """A thread's engines' memory: the wavefront's searches (`wave`), the edit distance's (`edit`, whose tally
    holds every engine's probes in a build with probes), `Ties.KSW2`'s writing again (`ties`), and seeded
    chaining's scratch buffers (`seeded`)."""

    var wave: WavefrontSpace
    var edit: EditSpace
    var ties: TieBuffers
    var seeded: SeededSpace

    def __init__(out self):
        """Nothing built yet: the first pair builds what it needs."""
        self.wave = WavefrontSpace()
        self.edit = EditSpace()
        self.ties = TieBuffers()
        self.seeded = SeededSpace()

    def penalties_for(mut self, costs: Costs) raises AlignmentError -> Penalties:
        """The wavefront's penalties for `costs`, worked out once for a batch's costs (see
        `WavefrontSpace.penalties_for`)."""
        return self.wave.penalties_for(costs)

    def tally_wavefronts(mut self, started: Int):
        """The wavefronts' probes since the last call into the tally, with the time since `started` (see
        `WavefrontSpace.tally_into`)."""
        self.wave.tally_into(self.edit.tally, started)
