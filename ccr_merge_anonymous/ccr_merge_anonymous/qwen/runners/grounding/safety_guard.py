"""Pre-import guards; old files immutable, only owned candidate-cache temporaries deletable."""
import os,socket,sys,stat

def install_guard(root,cache=None):
    root=os.path.realpath(root); cache=os.path.realpath(cache) if cache is not None else None
    created=set()
    def normalized(value):
        if isinstance(value,int):
            try:return os.readlink('/proc/self/fd/%d'%value)
            except OSError:return None
        if not isinstance(value,(str,bytes,os.PathLike)): return None
        return os.path.abspath(os.fsdecode(value))
    def within(path,parent=root):return path==parent or path.startswith(parent+os.sep)
    if cache is not None and not within(cache):raise PermissionError('cache outside isolated search')
    def addressed(value,fd=None):
        if isinstance(value,(str,bytes,os.PathLike)) and not os.path.isabs(value) and isinstance(fd,int) and fd>=0:
            return os.path.join(os.readlink('/proc/self/fd/%d'%fd),os.fsdecode(value))
        return value
    def checked(value):
        p=normalized(value)
        if p is None:return None
        r=os.path.realpath(p)
        for q in (p,r):
            name=os.path.basename(q)
            if name=='.env' or name.startswith('.env.'):raise PermissionError('environment file access blocked')
        return r
    def writable(value,allow_existing_directory=False):
        p=checked(value)
        if p is None or not within(p):raise PermissionError('write outside isolated search blocked')
        if os.path.lexists(p) and p not in created:
            if not (allow_existing_directory and os.path.isdir(p)):raise PermissionError('preexisting file mutation blocked')
        return p
    def audit(event,args):
        if event=='open':
            checked(args[0]);mode=args[1];flags=args[2] if isinstance(args[2],int) else 0
            writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)
            # The real adapter creates its candidate cache after this guard;
            # therefore tempfile's directory placeholder is already owned.
            if writing:
                if normalized(args[0])=='/dev/null':
                    info=os.lstat('/dev/null')
                    if stat.S_ISCHR(info.st_mode) and os.major(info.st_rdev)==1 and os.minor(info.st_rdev)==3:return
                created.add(writable(args[0]))
        elif event in ('os.remove','os.rmdir'):
            p=checked(addressed(args[0],args[1] if len(args)>1 else None))
            if cache is None or p not in created or not within(p,cache):raise PermissionError('only owned candidate-cache temp cleanup allowed')
        elif event=='os.mkdir':
            p=writable(addressed(args[0],args[2] if len(args)>2 else None),True)
            if not os.path.exists(p):created.add(p)
        elif event=='os.rename':
            a=writable(addressed(args[0],args[2] if len(args)>2 else None))
            b=writable(addressed(args[1],args[3] if len(args)>3 else None));created.add(b)
        elif event in ('os.chmod','os.utime','os.truncate'):
            writable(args[0])
        elif event in ('os.listdir','os.scandir','os.chdir') and args:checked(args[0])
        elif event in ('os.symlink','os.link'):raise PermissionError('link mutation blocked')
        elif event=='subprocess.Popen' and os.path.basename(os.fsdecode(args[0]))=='git':raise PermissionError('Git disabled')
        elif event in ('socket.connect','socket.getaddrinfo','socket.gethostbyname','socket.gethostbyaddr'):
            if event!='socket.connect' or args[0].family in (socket.AF_INET,socket.AF_INET6):raise PermissionError('network disabled')
    sys.addaudithook(audit)
    return audit
