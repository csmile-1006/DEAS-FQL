# Standard agents
from agents.qcfql import QCFQLAgent
from agents.deas import DEASAgent
from agents.fql import FQLAgent
from agents.nfql import NFQLAgent

agents = dict(
    fql=FQLAgent,
    deas=DEASAgent,
    nfql=NFQLAgent,
    qcfql=QCFQLAgent,
)
