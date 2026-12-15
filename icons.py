import cairocffi as cairo, math
def draw(size, pad, path, bg=(0.769,0.141,0.102)):
    s=cairo.ImageSurface(cairo.FORMAT_ARGB32,size,size); c=cairo.Context(s)
    c.set_source_rgb(*bg); c.paint()
    k=size*(1-2*pad)/100; ox=oy=size*pad
    def P(x,y): return ox+x*k, oy+y*k
    # suelo
    c.set_source_rgb(0.89,0.63,0.0); c.move_to(0,P(0,86)[1]); c.curve_to(*P(30,78),*P(70,78),size,P(0,86)[1]); c.line_to(size,size); c.line_to(0,size); c.close_path(); c.fill()
    # torre
    c.set_source_rgb(1,1,1); c.move_to(*P(40,84)); c.line_to(*P(44,44)); c.line_to(*P(56,44)); c.line_to(*P(60,84)); c.close_path(); c.fill()
    c.move_to(*P(42,45)); c.line_to(*P(50,36)); c.line_to(*P(58,45)); c.close_path(); c.fill()
    c.set_source_rgb(*bg); c.rectangle(*P(47.5,70), 5*k, 14*k); c.fill()
    # aspas
    cx,cy=P(50,44); c.set_source_rgb(1,1,1)
    for i in range(4):
        a=math.radians(20+90*i); c.save(); c.translate(cx,cy); c.rotate(a)
        c.set_line_width(2.2*k); c.move_to(0,0); c.line_to(38*k,0); c.stroke()
        c.rectangle(10*k,0,28*k,9*k); c.set_line_width(1.6*k); c.stroke()
        for j in range(1,4): c.move_to((10+7*j)*k,0); c.line_to((10+7*j)*k,9*k); c.stroke()
        c.restore()
    c.arc(cx,cy,3.5*k,0,2*math.pi); c.fill()
    s.write_to_png(path)
draw(192,0.06,'web/icons/icon-192.png'); draw(512,0.06,'web/icons/icon-512.png')
draw(512,0.16,'web/icons/maskable-512.png'); draw(180,0.06,'web/icons/apple-touch-icon.png'); draw(32,0.02,'web/icons/favicon-32.png')
