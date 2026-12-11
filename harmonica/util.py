"""
Utility module.
Constants & auxiliary functions.

"""

from typing import Optional
import re
import numpy
import torch
import pandas

from itertools import combinations


# Maximum allowed length to read from TbT PVs
LIMIT:int = 8192


# Circumference
LENGTH:float = 366.075


# Generate TbT PV name
def pv_make(name:str,
            plane:str,
            prefix:str='H',
            flag:bool=False) -> str:
    """
    Generate PV name for given BPM name and data plane.

    Note, use harmonica PV prefix if flag is True

    Parameters
    ----------
    name: str
        BPM name
    plane: str
        selected plane (x, y or i)
    prefix: str, default='H'
        PV prefix

    Returns
    -------
    PV name (str)

    """
    return f'{prefix}:{name}:DATA:{plane.upper()}'


# Filter BPM dictionary by regex patterns
def bpm_select(bpm:dict,
               skip:Optional[list]=None,
               only:Optional[list]=None) -> dict:
    """
    Filter BPM dictionary using regular expression patterns.

    Parameters
    ----------
    bpm: dict
        BPM data dictionary {name: value}
    skip: list, default=None
        regex patterns to skip matching BPM names
    only: list, default=None
        regex patterns to keep matching BPM names

    Returns
    -------
    Filtered BPM dictionary (dict)

    """
    if skip and only:
        raise ValueError('error: --skip and --only are mutually exclusive')

    names = [*bpm]

    def match(patterns:list, option:str) -> set:
        selected = set()
        for pattern in patterns:
            try:
                regex = re.compile(pattern, re.IGNORECASE)
            except re.error as exception:
                raise ValueError(f'error: invalid regex pattern {pattern!r} for {option}: {exception}') from exception
            matched = [name for name in names if regex.search(name)]
            if not matched:
                raise ValueError(f'error: regex pattern {pattern!r} for {option} does not match any BPM')
            selected.update(matched)
        return selected

    if skip:
        selected = match(skip, 'skip')
        return {name: value for name, value in bpm.items() if name not in selected}

    if only:
        selected = match(only, 'only')
        return {name: value for name, value in bpm.items() if name in selected}

    return bpm.copy()


# Generate DB location record
def record_make(name:str, prefix:str='H') -> str:
    """
    Generate DB location record for given location name.

    Parameters
    ----------
    name: str
        location name
    dispersion: bool, default=False
        dispersion flag

    Returns
    -------
    DB location record (str)

    """
    return f'''
    # {name}
    record(waveform, "{prefix}:{name}:TYPE")              {{field(NELM, "1")    field(FTVL, "STRING")}}
    record(waveform, "{prefix}:{name}:FLAG")              {{field(NELM, "1")    field(FTVL, "SHORT")}}
    record(waveform, "{prefix}:{name}:JOIN")              {{field(NELM, "1")    field(FTVL, "SHORT")}}
    record(waveform, "{prefix}:{name}:RISE")              {{field(NELM, "1")    field(FTVL, "SHORT")}}
    record(waveform, "{prefix}:{name}:TIME")              {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:MODEL:BX")          {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:MODEL:AX")          {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:MODEL:FX")          {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:MODEL:DX")          {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:MODEL:BY")          {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:MODEL:AY")          {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:MODEL:FY")          {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:MODEL:DY")          {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:MODEL:SIGMA_BX")    {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:MODEL:SIGMA_AX")    {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:MODEL:SIGMA_FX")    {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:MODEL:SIGMA_DX")    {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:MODEL:SIGMA_BY")    {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:MODEL:SIGMA_AY")    {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:MODEL:SIGMA_FY")    {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:MODEL:SIGMA_DY")    {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:DATA:X")            {{field(NELM, "8192") field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:NOISE:X")           {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:SNR:X")             {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:DATA:Y")            {{field(NELM, "8192") field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:NOISE:Y")           {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:SNR:Y")             {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:DATA:I")            {{field(NELM, "8192") field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:FREQUENCY:VALUE:X") {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:FREQUENCY:VALUE:Y") {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:FREQUENCY:ERROR:X") {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:FREQUENCY:ERROR:Y") {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:AMPLITUDE:VALUE:X") {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:AMPLITUDE:VALUE:Y") {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:AMPLITUDE:ERROR:X") {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:AMPLITUDE:ERROR:Y") {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:PHASE:VALUE:X")     {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:PHASE:VALUE:Y")     {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:PHASE:ERROR:X")     {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:PHASE:ERROR:Y")     {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:AMPLITUDE:IX:VALUE"){{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:AMPLITUDE:IY:VALUE"){{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:AMPLITUDE:IX:ERROR"){{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:AMPLITUDE:IY:ERROR"){{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:AMPLITUDE:BX:VALUE"){{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:AMPLITUDE:BY:VALUE"){{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:AMPLITUDE:BX:ERROR"){{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:AMPLITUDE:BY:ERROR"){{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:PHASE:AX:VALUE")    {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:PHASE:BX:VALUE")    {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:PHASE:AY:VALUE")    {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:PHASE:BY:VALUE")    {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:PHASE:AX:ERROR")    {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:PHASE:BX:ERROR")    {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:PHASE:AY:ERROR")    {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:PHASE:BY:ERROR")    {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:RATIO:VALUE:X")     {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:RATIO:ERROR:X")     {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:RATIO:VALUE:Y")     {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:RATIO:ERROR:Y")     {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:VALUE:DX")          {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:VALUE:DY")          {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:ERROR:DX")          {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:ERROR:DY")          {{field(NELM, "1")    field(FTVL, "DOUBLE")}}
    record(waveform, "{prefix}:{name}:ANOMALY")           {{field(NELM, "1")    field(FTVL, "SHORT")}}
    '''


# Load data to location record
def record_load(name:str,
                data:dict,
                prefix:str='H',
                connection_timeout:float=1.0,
                dispersion:bool=False) -> None:
    """
    Load data into epics process variables for given location.

    Parameters
    ----------
    name: str
        location name
    data: dict
        location data
        {TYPE:str, FLAG:int, JOIN:int, RISE:int, TIME:float, *:float}
    prefix: str, default='H'
        PV prefix
    dispersion: bool, default=False
        dispersion flag


    Returns
    -------
    None

    """
    import epics

    epics.caput(f'{prefix}:{name}:TYPE', data.get('TYPE'), connection_timeout=connection_timeout)
    epics.caput(f'{prefix}:{name}:FLAG', data.get('FLAG'), connection_timeout=connection_timeout)
    epics.caput(f'{prefix}:{name}:JOIN', data.get('JOIN'), connection_timeout=connection_timeout)
    epics.caput(f'{prefix}:{name}:RISE', data.get('RISE'), connection_timeout=connection_timeout)
    epics.caput(f'{prefix}:{name}:TIME', data.get('TIME'), connection_timeout=connection_timeout)

    epics.caput(f'{prefix}:{name}:MODEL:BX', data.get('BX'), connection_timeout=connection_timeout)
    epics.caput(f'{prefix}:{name}:MODEL:AX', data.get('AX'), connection_timeout=connection_timeout)
    epics.caput(f'{prefix}:{name}:MODEL:FX', data.get('FX'), connection_timeout=connection_timeout)

    epics.caput(f'{prefix}:{name}:MODEL:BY', data.get('BY'), connection_timeout=connection_timeout)
    epics.caput(f'{prefix}:{name}:MODEL:AY', data.get('AY'), connection_timeout=connection_timeout)
    epics.caput(f'{prefix}:{name}:MODEL:FY', data.get('FY'), connection_timeout=connection_timeout)

    if dispersion:
        epics.caput(f'{prefix}:{name}:MODEL:DX', data.get('DX'), connection_timeout=connection_timeout)
        epics.caput(f'{prefix}:{name}:MODEL:DY', data.get('DY'), connection_timeout=connection_timeout)

    epics.caput(f'{prefix}:{name}:MODEL:SIGMA_BX', data.get('SIGMA_BX'), connection_timeout=connection_timeout)
    epics.caput(f'{prefix}:{name}:MODEL:SIGMA_AX', data.get('SIGMA_AX'), connection_timeout=connection_timeout)
    epics.caput(f'{prefix}:{name}:MODEL:SIGMA_FX', data.get('SIGMA_FX'), connection_timeout=connection_timeout)

    epics.caput(f'{prefix}:{name}:MODEL:SIGMA_BY', data.get('SIGMA_BY'), connection_timeout=connection_timeout)
    epics.caput(f'{prefix}:{name}:MODEL:SIGMA_AY', data.get('SIGMA_AY'), connection_timeout=connection_timeout)
    epics.caput(f'{prefix}:{name}:MODEL:SIGMA_FY', data.get('SIGMA_FY'), connection_timeout=connection_timeout)

    if dispersion:
        epics.caput(f'{prefix}:{name}:MODEL:SIGMA_DX', data.get('SIGMA_DX'), connection_timeout=connection_timeout)
        epics.caput(f'{prefix}:{name}:MODEL:SIGMA_DY', data.get('SIGMA_DY'), connection_timeout=connection_timeout)


# Load TbT data from file
def data_load(plane:str,
              file:str) -> numpy.ndarray:
    """
    Load TbT data for selected plane from file (pickled dataframe).

    Parameters
    ----------
    plane: str
        selected plane ('X', 'Y' or 'I')
    file: str
        input file name (picked dataframe)

    Returns
    -------
    TbT data for selected plane (numpy.ndarray)

    """
    return numpy.array(pandas.read_pickle(file)[plane].tolist())


# Remainder with offset
def mod(x:float,
        y:float,
        z:float=0.0) -> float:
    """
    Return the remainder on division of x by y with offset z.

    Note, float value is returned

    """
    return x - ((x - z) - (x - z) % y)


# Chain
def chain(pairs):
    """
    Generate chain from location pairs.

    [[1, 2], [2, 3], [10, 11], [11, 12]] -> [[1, 2, 3], [10, 11, 12]]

    """
    table, chain = [], []

    for i in numpy.unique(numpy.array(pairs).flatten()):
        if chain == []:
            chain.append(i)
            value = i
            continue
        if i == value + 1:
            chain.append(i)
            value = i
            continue
        table.append(chain)
        chain = []
        chain.append(i)
        value = i
    else:
        table.append(chain)

    return table


# Generate indices of other locations
def generate_other(probe:int,
                   limit:int,
                   flags:list,
                   *,
                   inverse:bool=True,
                   forward:bool=True) -> list:
    """
    Generate indices of other locations for given probe location, limit range and flags.


    Parameters
    ----------
    probe: int
        probe index
    limit: int
        maximum distance from the probed location
    flags: list
        virtual/monitor flags 0/1 for each location
    inverse: bool
        flag to move in the inverse direction
    forward: bool
        flag to move in the forward direction

    Returns
    -------
    other (list)

    """
    other:list[int] = []
    total = len(flags)

    local = []
    index = probe
    while inverse:
        index -= 1
        if flags[int(mod(index, total))] == 1:
            local.append(index)
        if len(local) == limit:
            break
    other.extend(reversed(local))

    local = []
    index = probe
    while forward:
        index += 1
        if flags[int(mod(index, total))] == 1:
            local.append(index)
        if len(local) == limit:
            break
    other.extend(local)

    return other


# Generate pairs
def generate_pairs(limit:int,
                   count:int,
                   *,
                   probe:int=0,
                   table:Optional[list]=None,
                   dtype:torch.dtype=torch.int64,
                   device:torch.device=torch.device('cpu')) -> torch.Tensor:
    """
    Generate combinations of unique pairs of the probed location with other locations.

    Note, the probed location has index 0, other locations are in range defined by limit if table is None

    Parameters
    ----------
    limit: int
        maximum distance from the probed location
    count: int
        number of unique locations in combination
    table: list
        list of other indices

    Returns
    -------
    [..., [combination_i], ...]

    """
    other = [i for i in range(-limit, 1 + limit) if i != 0] if table is None else table
    pairs = [[probe, i] for i in other]
    combo = torch.tensor([*combinations(pairs, count)], dtype=dtype, device=device)
    return combo[(combo - probe).abs().flatten(1).max(1).values.argsort()]


# Make mark from mask
def make_mark(size:int,
              mask:torch.Tensor,
              *,
              dtype:torch.dtype=torch.int64,
              device:torch.device=torch.device('cpu')) -> torch.Tensor:
    """
    Compute mark for given mask.

    Parameters
    ----------
    size: int
        data size
    mask: torch.Tensor
        bool mask

    Returns
    -------
    mark (torch.Tensor)

    """
    return torch.arange(size, dtype=dtype, device=device)[mask]


# Make mask from mark
def make_mask(size:int,
              mark:torch.Tensor, *,
              dtype:torch.dtype=torch.bool,
              device:torch.device=torch.device('cpu')) -> torch.Tensor:
    """
    Compute mask for given mark.

    Parameters
    ----------
    size: int
        data size
    mark: torch.Tensor
        data indices

    Returns
    -------
    mask (torch.Tensor)

    """
    mask = torch.zeros(size, dtype=dtype, device=device)
    mask[mark] = True
    return mask


# Read TFS table
def read_tfs(file:str) -> tuple[dict, dict]:
    """
    Read TFS table.

    Parameters
    ----------
    file: str
        input file name

    Returns
    -------
    head and data dictionaries (tuple[dict, dict])
    head is a dictionary with parameters {key: value}
    data is a dictionary with columns {name: {..., key: value, ...}

    """
    head, data = {}, {}

    with open(file) as stream:

        for line in stream:

            if line.startswith('@'):
                _, key, description, *value = line.split()
                unit = str if description.endswith('s') else float
                head[key] = unit((' '.join(value)).replace('"', ''))
                continue

            if line.startswith('*'):
                _, _, *keys = line.split()
                continue

            if line.startswith('$'):
                _, *descriptions = line.split()
                units = [{'%s': str, '%le': float}[description] for description in description]
                continue

            values = line.split()
            name, *values = [unit(value.replace('"','')) for unit, value in zip(units, values)]
            data[name] = {key: value for key, value in zip(keys, values)}

    return head, data


# Flatten a nested tuple
def flatten(data):
    """
    Flatten a nested tuple.

    Parameters
    ----------
    data: tuple
        input tuple

    Returns
    -------
    flattened tuple (tuple)

    """
    if isinstance(data, tuple):
        for x in data:
            yield from flatten(x)
    else:
        yield data


def fst(array):
    """
    Returns the first elemet.

    """
    x, *_ = array
    return x


def lst(array):
    """
    Returns the last element.

    """
    *_, x = array
    return x


def rst(array):
    """
    Returns all but the last element.

    """
    *x, _ = array
    return x


def mst(array):
    """
    Returns all but the first element.

    """
    _, *x = array
    return x


def main():
    pass


if __name__ == '__main__':
    main()
