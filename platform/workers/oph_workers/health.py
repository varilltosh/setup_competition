"""Container healthcheck: python -m oph_workers.health <queue>  -> exit 0 if this container's RQ worker is registered
and has sent a heartbeat recently."""
import sys
import socket
from datetime import datetime, timezone

from redis import Redis
from rq import Worker

from oph_common import config

queue = sys.argv[1]
name = f"{queue}-{socket.gethostname()}"
try:
    r = Redis.from_url(config.REDIS_URL, socket_timeout=3)
    for w in Worker.all(connection=r):
        if w.name == name:
            hb = w.last_heartbeat
            if hb is None:
                sys.exit(0)
            age = (datetime.now(timezone.utc) - hb.replace(tzinfo=timezone.utc)).total_seconds()
            sys.exit(0 if age < 600 else 1)
except Exception as e:
    print(e)
sys.exit(1)
