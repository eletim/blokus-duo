"""Build only the independent policy module, never overwrite prior kernels."""
import sys,subprocess,sysconfig,json,hashlib,time
from pathlib import Path
R=Path(__file__).resolve().parents[1];out=R/'.native/nnue-native-control';out.mkdir(parents=True,exist_ok=True);src=R/'blokus/nnue_control_profile.pyx';start=time.perf_counter()
subprocess.run([sys.executable,'-m','cython',str(src),'-o',str(out/'nnue_control_profile.c')],check=True)
flags=['-O3','-march=native','-ffp-contract=off','-fPIC','-shared','-std=c11','-I'+sysconfig.get_paths()['include'],'-I'+str(R/'blokus')]
compiler=[sys.executable,'-m','ziglang','cc'];dest=R/'blokus'/('nnue_control_profile'+sysconfig.get_config_var('EXT_SUFFIX'))
subprocess.run([*compiler,*flags,str(out/'nnue_control_profile.c'),'/lib/x86_64-linux-gnu/libmvec.so.1','-o',str(dest)],check=True)
(out/'build.json').write_text(json.dumps({'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'binary_sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'flags':flags,'compiler':subprocess.check_output([*compiler,'--version'],text=True),'seconds':time.perf_counter()-start},indent=2))
