from extend import *
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=2) as ex: list(ex.map(run_case,[('ring4','zero',.005,150.),('ring6','zero',.005,150.)]))
