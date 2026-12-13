import re, glob
defined = set()
for f in glob.glob('/tmp/zta/paper/tables/macros_*.tex'): defined |= set(re.findall(r'\\newcommand\{\\([A-Za-z]+)\}', open(f).read()))
used = {}
for f in sorted(glob.glob('/tmp/zta/paper/parts/s[0-9]*.tex')):
    if 'old' in f: continue
    for m in re.findall(r'\\([A-Za-z]+)', open(f).read()):
        if re.match(r'^(tr|ev|pol|reg|ctx|fric|lhs|fone|prec|rec[a-z]|fpr|tprone|ece|brier|leak|oc[a-z]|cbF|cal|low|mmd|lof|clo|lo[a-z]|cl[a-z]|sh|ver)', m) and m not in defined and m not in ('right','left','leq','geq','rightarrow','leftarrow','ref','label','cite','cdot','caption','centering','includegraphics','item','input','resizebox','textbf','textit','emph','paragraph','section','subsection','subsubsection','mathcal','mathbb','mathrm','mathbf','lambda','rho','omega','varphi','phi','tau','theta','kappa','eta','alpha','times','left','sigma','Delta','pi','approx','ldots','dots','leftrightarrow','cdots','recall','sim','less','tag','relax','clearpage','centering','mid','sum','frac','le','ge','ll','gg','cline','chapter','clubpenalty','color','clearpage','citep','lceil','rceil','lfloor','rfloor','rm','cal','cap'):
            used.setdefault(m, set()).add(f.split('/')[-1])
for m, fs in sorted(used.items()): print(m, sorted(fs))
