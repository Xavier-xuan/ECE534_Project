"""Lookup for measured replica fractions. No GPU data are read on this path."""

FRACTIONS = (0.25, 0.5, 0.75, 1.0)


def replica_bucket(rows):
    if rows <= 8:
        return '1-8'
    if rows <= 16:
        return '9-16'
    if rows <= 32:
        return '17-32'
    return '33+'


def replica_fraction(cfg, rows):
    return cfg.get('replica_buckets', {}).get(replica_bucket(rows), cfg['replica_fraction'])
