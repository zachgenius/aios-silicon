"""E569. Recheck one-input, 32-output KVM comparisons and diagnostic replay."""
from pathlib import Path
from statistics import median
import re,sys
from hardware import need


def review(folder):
    controls=[]
    measured=[]
    golden=None
    for tag in ('6a','8a','8b','6b'):
        lines=(folder/f'decode-{tag}.log').read_text().splitlines()
        profiled=tag.startswith('8')
        size=5 if profiled else 4
        need(len(lines)==6*size+1 and lines[-1]=='AIOS DONE','frame count')
        for i in range(6):
            frame=lines[i*size:(i+1)*size]
            need(frame[0]=='AIOS INFER' and re.fullmatch(r'INFER_US [0-9]+',frame[1]),'timer')
            us=int(frame[1].split()[1])
            need(us>0 and re.fullmatch(r'AIOS IDS( [0-9]+){32}',frame[2]) and
                 frame[3]=='AIOS ROWCHECK 745301062','E567 trajectory check')
            if golden is None:
                golden=frame[2]
            need(frame[2]==golden,'trajectory changed')
            if not profiled:
                if i:
                    controls.append(us)
                continue
            need(frame[4].startswith('AIOS PROFILE '),'missing profile')
            steps,jobs,volume,total,linear,tail,empty,stream,hot,full=map(int,frame[4].split()[2:])
            need((steps,jobs,volume)==(32,197,1191968768),'projection schedule')
            need(0<tail<linear<total and min(empty,stream,hot,full)>0,'invalid counters')
            if i:
                # Approximate ms using the same request's host interval. Report
                # measured fractions independently of this clock conversion.
                per_tick=us/1000/total
                measured.append((us,100*linear/total,100*tail/total,100*steps*empty/total,
                                 *[v*per_tick for v in (total/steps,linear/steps,tail/steps,
                                                         empty,stream,hot,full)],
                                 volume/(stream*per_tick*1e6)))
    print(golden)
    print('control us',controls,'median',median(controls),'ms/step',median(controls)/32000)
    labels=['instrumented us','linear %','publisher tail %','empty equivalent %',
            'step ms','linear ms','publisher tail ms','empty ms','stream ms','hot dot ms',
            'full dot ms','logical stream GB/s']
    for label,values in zip(labels,zip(*measured),strict=True):
        print(label,'median',round(median(values),4),'samples',[round(x,4) for x in values])
    print('PASS 4 boots, 24 identical 32-output trajectories and row checksums, first request excluded')

if __name__=='__main__':
    review(Path(sys.argv[1]))
