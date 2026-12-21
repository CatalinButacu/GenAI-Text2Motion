import pytest
import torch
from control import VelocityProjection, command


@pytest.mark.parametrize("length",[1,3])
def test_control(length):
    base=torch.nn.Linear(4,8)
    x=torch.arange(2*length*4,dtype=torch.float32).reshape(2,length,4)
    layer=VelocityProjection(base,4,8)
    tag=command(x,[0.,1.])
    assert torch.equal(layer(tag),base(x))
    layer(tag)[1].sum().backward()
    assert layer.direction.grad is not None
    with torch.no_grad():
        layer.direction.fill_(2.)
    assert torch.equal(layer(x),layer(command(x,[.5,.5])))
    torch.testing.assert_close(layer(tag)[0],base(x)[0]-1)
    torch.testing.assert_close(layer(tag)[1],base(x)[1]+1)
    assert command(x[:,0],[0.,1.]).shape==(2,1,5)
    for bad in ([0.],[-1.,0.],[0.,2.],[0.,float("nan")]):
        with pytest.raises(ValueError):
            command(x,bad)
