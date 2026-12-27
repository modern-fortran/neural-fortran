program test_dense_layer
  use nf, only: dense, layer, relu, sigmoid, softmax
  use nf_activation, only: activation_function
  use nf_dense_layer, only: dense_layer
  use tuff, only: test, test_result
  implicit none
  type(layer) :: layer1, layer2, layer3
  type(test_result) :: tests

  layer1 = dense(10)
  layer2 = dense(10, activation=relu())
  layer3 = dense(20)
  call layer3 % init(layer1)

  tests = test("test_dense_layer", [ &
    test("layer name is set", layer1 % name == 'dense'), & 
    test("layer shape is correct", all(layer1 % layer_shape == [10])), &
    test("layer is initialized", layer3 % initialized), &
    test("layer's default activation is sigmoid", layer1 % activation == 'sigmoid'), &
    test("user set activation works", layer2 % activation == 'relu'), &
    test("layer initialized after init", layer3 % initialized), &
    test("layer input shape is set after init", all(layer3 % input_layer_shape == [10])), &
    test(gradients_sigmoid), &
    test(gradients_softmax) &
  ])

  if (.not. tests % ok) stop 1

contains

  type(test_result) function gradients_sigmoid() result(res)
    ! Weight and bias gradients of an elementwise activation match
    ! finite differences.
    res % name = 'dense layer gradients match finite differences (sigmoid)'
    res % ok = gradients_match_finite_differences(sigmoid())
  end function gradients_sigmoid

  type(test_result) function gradients_softmax() result(res)
    ! Softmax couples its outputs; the gradients must account for the
    ! off-diagonal terms of its Jacobian.
    res % name = 'dense layer gradients match finite differences (softmax)'
    res % ok = gradients_match_finite_differences(softmax())
  end function gradients_softmax

  logical function gradients_match_finite_differences(activation) result(ok)
    ! Compare the gradients computed by the dense layer backward pass
    ! with central finite differences of the quadratic loss
    ! L = sum((output - target)**2) / 2.
    class(activation_function), intent(in) :: activation
    integer, parameter :: n_in = 3, n_out = 4
    real, parameter :: h = 1e-2, tolerance = 1e-3
    type(dense_layer) :: dl
    real :: x(n_in), target(n_out)
    real :: w0(n_in, n_out), b0(n_out), e_w(n_in, n_out), e_b(n_out)
    real :: dw_fd(n_in, n_out), db_fd(n_out)
    integer :: i, j

    x = [0.5, -1., 2.]
    target = [0., 1., 0., 0.]

    dl = dense_layer(n_out, activation)
    call dl % init([n_in])

    ! Deterministic parameters that give a confident, non-uniform output
    do j = 1, n_out
      do i = 1, n_in
        w0(i,j) = 0.3 * real(i) - 0.45 * real(j) + 0.2 * real(i * j) - 0.5
      end do
    end do
    b0 = [0.1, -0.2, 0.3, 0.]
    dl % weights = w0
    dl % biases = b0

    ! Analytical gradients
    call dl % forward(x)
    dl % dw = 0
    dl % db = 0
    call dl % backward(x, dl % output - target)

    ! Numerical gradients
    do j = 1, n_out
      e_b = 0
      e_b(j) = h
      db_fd(j) = (loss(activation, x, target, w0, b0 + e_b) &
                - loss(activation, x, target, w0, b0 - e_b)) / (2 * h)
      do i = 1, n_in
        e_w = 0
        e_w(i,j) = h
        dw_fd(i,j) = (loss(activation, x, target, w0 + e_w, b0) &
                    - loss(activation, x, target, w0 - e_w, b0)) / (2 * h)
      end do
    end do

    ok = all(abs(dl % db - db_fd) < tolerance) &
      .and. all(abs(dl % dw - dw_fd) < tolerance)

  end function gradients_match_finite_differences

  real function loss(activation, x, target, w, b) result(l)
    ! Quadratic loss of a dense layer with weights w and biases b
    class(activation_function), intent(in) :: activation
    real, intent(in) :: x(:), target(:), w(:,:), b(:)
    type(dense_layer) :: probe
    probe = dense_layer(size(b), activation)
    call probe % init([size(x)])
    probe % weights = w
    probe % biases = b
    call probe % forward(x)
    l = sum((probe % output - target)**2) / 2
  end function loss

end program test_dense_layer
